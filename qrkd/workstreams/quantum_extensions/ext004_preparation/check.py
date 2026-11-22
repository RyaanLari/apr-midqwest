"""One-thread synthetic gradient, queue, practical-boundary and throughput checks for the design."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import time

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import psutil
import torch
from design import (CFG, HERE, bounds, digest, family, grams, kd_background, queue, relation,
                    replication_choice, schedule, teacher_block, bandwidth_from_fit_teacher)
from qrkd.vision_models import build_vision_model


def custody_and_queue():
    packet = json.loads((HERE / "components.json").read_bytes())
    comp = packet["components"]
    assert digest(comp) == packet["summary"]["ledger_sha256"]
    memberships = [{r["group"] for r in comp[k]} for k in ("fit","development","usps_conditional")]
    assert [len(m) for m in memberships] == [3072,2048,2048]
    assert sum(map(len,memberships)) == len(set.union(*memberships))
    q = queue(comp)
    for seed in CFG["seeds"]:
        jobs = [j for j in q if j["seed"] == seed]
        assert len(jobs) == len(set(j["arm"] for j in jobs)) == len(CFG["arms"])
        assert len({j["ordered_batches_sha256"] for j in jobs}) == 1
        assert all(len(v) == CFG["batch"] for v in schedule(comp, seed))
    assert len(set(j["ordered_batches_sha256"] for j in q)) == 8
    assert not set(CFG["seeds"]) & set(CFG["replication_seeds"])
    assert not CFG["nominees"] and not CFG["official_extension_lane_eligible"]
    fake = {arm: {s: 1000 for s in CFG["seeds"]} for arm in CFG["arms"]}
    assert replication_choice(fake,2048) is None
    tested = []
    for c in CFG["contrasts"]:
        fake[c["candidate"]] = {s: 1100 for s in CFG["seeds"]}
        assert replication_choice(fake,2048) == c["id"]
        fake[c["candidate"]] = {s: 1000 for s in CFG["seeds"]}
        other = queue(comp,replication=c["id"])
        assert {v["arm"] for v in other} == set([c["candidate"],*c["comparators"]])
        assert set(CFG["replication_seeds"]) == {v["seed"] for v in other}
        tested.append(len(other))
    # Two symmetric sibling gains can qualify simultaneously. Priority is structural.
    for c in (CFG["contrasts"][1], CFG["contrasts"][2]):
        fake[c["candidate"]] = {s: 1100 for s in CFG["seeds"]}
    assert replication_choice(fake,2048) == "depth"
    del fake["KD"][CFG["seeds"][0]]
    try:
        replication_choice(fake,2048)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing unpaired control was accepted")
    for sign in (-1, 1):
        assert bounds([50+sign]*8, [50]*8, 100, 10)["snapped"] == [sign*.01]*2
    return {"discovery_queue_sha256":digest(q), "jobs":len(q), "max_replicate_jobs":max(tested),
            "comparisons":family("axis"), "group_counts":[len(m) for m in memberships]}


def probes():
    torch.manual_seed(45061)
    n = CFG["batch"]
    x = torch.rand(n, 12, 4, 4, dtype=torch.float64).requires_grad_()
    t = torch.rand_like(x).requires_grad_()
    keys = [f"synthetic/{i}" for i in range(n)]
    bandwidth = bandwidth_from_fit_teacher(t)
    context = digest({"fixture":"random-teacher-v1", "tap_sha256":digest(t.detach().flatten().tolist())})
    records = {}
    for arm in CFG["arms"]:
        if arm == "KD":
            continue
        block = teacher_block(t,keys,arm,bandwidth,context)
        assert not block.target.requires_grad
        value = relation(x,keys,block,arm,bandwidth,context)
        g, target_g = torch.autograd.grad(value,(x,t), allow_unused=True)
        nrm = float(g.norm())
        assert target_g is None and nrm > 0 and torch.isfinite(g).all()
        direction = g/nrm
        h = 1e-5
        with torch.no_grad():
            fd = float((relation(x+h*direction,keys,block,arm,bandwidth,context) -
                        relation(x-h*direction,keys,block,arm,bandwidth,context))/(2*h))
        assert math.isclose(fd,nrm,rel_tol=1e-5,abs_tol=1e-13), (arm,fd,nrm)
        try:
            relation(x,keys[::-1],block,arm,bandwidth,context)
        except ValueError:
            pass
        else:
            raise AssertionError("Reversed teacher rows passed")
        for wrong in ((arm, bandwidth, "0"*64), (arm, bandwidth*2, context), ("KD", bandwidth, context)):
            try:
                relation(x, keys, block, *wrong)
            except ValueError:
                pass
            else:
                raise AssertionError("Stale teacher context passed")
        order = list(range(n))[::-1]
        rev = teacher_block(t[order],keys[::-1],arm,bandwidth,context)
        replay = relation(x[order],keys[::-1],rev,arm,bandwidth,context)
        assert abs(float(value.detach()-replay.detach())) < 1e-12
        records[arm] = {"raw_student_gradient_norm":nrm, "centered_directional_error":abs(fd-nrm)}
    return records


def engineering_times():
    """Synthetic model inputs only. Exercise forward/backward and discard all gradients."""
    torch.manual_seed(45137)
    model = build_vision_model("mnist","student")
    teacher = build_vision_model("mnist","teacher").eval().requires_grad_(False)
    images = torch.rand(CFG["batch"],1,28,28)
    labels = torch.arange(CFG["batch"])%10
    keys = [f"synthetic/timing/{i}" for i in range(len(images))]
    with torch.no_grad():
        teacher_logits, targets = teacher.forward_features(images)
        bw = bandwidth_from_fit_teacher(targets)
    context = digest({"fixture":"random-cnn-teacher-v1", "tap_sha256":digest(targets.flatten().tolist())})
    times = {}
    for arm, spec in CFG["arms"].items():
        samples = []
        for _ in range(4):
            start = time.perf_counter()
            block = None if arm == "KD" else teacher_block(targets,keys,arm,bw,context)
            prep = time.perf_counter()-start
            start = time.perf_counter()
            model.zero_grad(set_to_none=True)
            logits, raw = model.forward_features(images)
            loss = kd_background(logits,teacher_logits,labels)
            if block is not None:
                loss = loss + spec.get("coefficient",CFG["relation_coefficient"])*relation(raw,keys,block,arm,bw,context)
            loss.backward()
            assert torch.isfinite(model.trunk.conv1.weight.grad).all()
            samples.append((prep,time.perf_counter()-start))
        times[arm] = {"teacher_block_s":median(v[0] for v in samples[1:]),
                      "student_forward_backward_s":median(v[1] for v in samples[1:])}
    return times, sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cpu = psutil.Process()
    cpu.cpu_affinity([max(cpu.cpu_affinity())])
    audited = custody_and_queue()
    gradients = probes()
    times, params = engineering_times()
    result = {"code":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "dirty_at_run":subprocess.check_output(["git","status","--porcelain"],text=True).strip(),
              "torch":torch.__version__, "python":platform.python_version(), "affinity":cpu.cpu_affinity(),
              "queue":audited, "student_parameters":params, "gradients":gradients, "timing_s":times,
              "development_kernel_and_model_forward_backward_estimate_s":
                  CFG["steps"]*len(CFG["seeds"])*sum(sum(v.values()) for v in times.values()),
              "learning_updates_performed":0, "real_model_calls":0, "reserve_scores":0}
    if args.out:
        with args.out.open("x",encoding="utf-8",newline="\n") as handle:
            json.dump(result,handle,indent=2)
            handle.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("gradients","timing_s")},indent=2))
