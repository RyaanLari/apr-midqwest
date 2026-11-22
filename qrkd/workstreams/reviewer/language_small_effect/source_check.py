"""Independent executable checks on the exact small-effect pilot Git blobs (CPU only)."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types

import torch

PRODUCER = "1a6da8202b293373c2217439e9f437c4c02f0e92"
DIRECTORY = "workstreams/experiments/language_small_effect/"


def blob(ref, path):
    return subprocess.check_output(["git", "show", ref + ":" + path])


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(name, raw):
    module = types.ModuleType(name)
    module.__file__ = str(Path(__file__).with_name(name + ".py"))
    sys.modules[name] = module
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    return module


def expected_rejection(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("A mutated or exhausted scientific record was accepted")


def check_gate(run, sources, template):
    with tempfile.TemporaryDirectory() as d:
        dest = Path(d)
        review = dest / "review.json"
        good_review = {"execution_id": run.EXECUTION, "decision": "accepted_small_effect_source",
                       "reviewer_id": run.TRUSTED_REVIEWER, "source_sha256": sources}
        review.write_text(json.dumps(good_review))
        args = types.SimpleNamespace(gate=dest/"gate.json", independent_review=review, owner_id=run.OWNER,
                                     cpu_core=4, output=dest/"isolated", gate_sha256="")
        util = types.SimpleNamespace(machine_fingerprint=lambda: run.NODE, output_fingerprint=lambda path: "sandbox-identifier")
        gate = copy.deepcopy(template)
        gate.update(status="authorized", independent_review_sha256=run.sha(review), source_sha256=sources)
        gate["owner"]["output_path_sha256"] = "sandbox-identifier"

        def submit(data):
            args.gate.write_text(json.dumps(data))
            args.gate_sha256 = run.sha(args.gate)
            return run.verify_gate(args, util, sources)

        assert submit(gate)[0] == gate
        for field, value in {"status":"template_no_release", "max_invocations":2, "max_outer_invocation_s":1201,
                             "fit_tape_sha256":"stale", "development_ownership_sha256":"heldout",
                             "source_sha256":{}, "private_local_endpoint_escrow":False, "protected_lanes":True,
                             "public_development_results":True, "prior_wave_outer_gpu_s":0}.items():
            expected_rejection(lambda: submit({**gate, field: value}))
        review.write_text(json.dumps({**good_review, "reviewer_id":"producer"}))
        expected_rejection(lambda: submit({**gate, "independent_review_sha256":run.sha(review)}))
    return 11


def check_physical(fit, observer, contract):
    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(2, 1, bias=False)
            self.transformer = types.SimpleNamespace(h=[types.SimpleNamespace(attn=types.SimpleNamespace(c_attn=self.layer))])

    # Only device memory/timer instrumentation is replaced. Actual CPU autograd, AdamW,
    # native GradScaler found-inf/callback, counters and RNG use the signed observer.
    cuda = types.SimpleNamespace(**{name:lambda *unused: 0 for name in (
        "synchronize", "reset_peak_memory_stats", "memory_allocated", "memory_reserved",
        "max_memory_allocated", "max_memory_reserved")})
    bridge = types.SimpleNamespace(cuda=cuda, get_rng_state=torch.get_rng_state, set_rng_state=torch.set_rng_state)
    def canonical(x):
        return digest(json.dumps(x, sort_keys=True).encode())
    base = types.SimpleNamespace(torch=bridge, digest=canonical)
    cfg = types.SimpleNamespace(eos_token_id=0)
    reg = {"native_training":{"language":{}}, "losses":{}}
    plan = {"pairs":[[0,1],[0,1]], "triples":[], "keys":["a","b"]}
    expected = {"owned_targets":5, "pair_occurrences":2, "relation_sha256":canonical(plan)}
    trial = types.SimpleNamespace(relation_coefficient=.025)
    outcomes = []
    for arm in (contract.KD, contract.L2):
        torch.manual_seed(32991)
        teacher, student = Fixture().requires_grad_(False), Fixture()
        opt = torch.optim.AdamW(student.parameters(), lr=.001)
        scaler = torch.amp.GradScaler("cpu", init_scale=8)
        for logical,overflow in ((1,True),(1,False),(2,False)):
            rng_before = torch.get_rng_state().clone()
            theta_before = student.layer.weight.detach().clone()
            opt_before = observer.optimizer_sha(torch,opt)
            def update(*unused):
                opt.zero_grad(set_to_none=True)
                pre = scaler.get_scale()
                task = (student.layer.weight * torch.rand_like(student.layer.weight)).sum()
                aux = (student.layer.weight**2).sum()
                ce, kd = task + 2., task + 1.
                obj = (.5*ce + .5*kd)/5 + (.025*aux if arm == contract.L2 else 0)
                scaler.scale(obj).backward()
                if overflow:
                    student.layer.weight.grad[0,0] = float("inf")
                scaler.step(opt)
                scaler.update()
                return {"task_ce_sum":float(ce.detach()), "kd_sum":float(kd.detach()),
                        "objective":float(obj.detach()), "valid_targets":5, "optimizer_applied":not overflow,
                        "scale_before":pre, "scale_after":scaler.get_scale(),
                        "relation":{**plan,"raw_losses":{"relation":float(aux.detach())}} if arm==contract.L2 else None}
            _, row = fit.observe_route(base,types.SimpleNamespace(train_update=update),observer,teacher,student,opt,
                                       scaler,None,cfg,reg,trial,arm,expected,logical)
            assert row["optimizer_step_calls"]==int(not overflow)
            if overflow:
                assert torch.equal(rng_before,torch.get_rng_state())
                assert torch.equal(theta_before,student.layer.weight) and observer.optimizer_sha(torch,opt)==opt_before
            else:
                assert not torch.equal(theta_before,student.layer.weight)
            outcomes.append([arm, logical, row["outcome"], row["adam_step_after"], row["amp_after"]["scale"]])
    cases = 0
    for applied in range(128):
        for skip in range(6):
            check = lambda: contract.capacity(applied,applied+skip,skip)
            if skip>=4:
                expected_rejection(check)
            else:
                assert check() is (applied<127)
            cases += 1
    return outcomes,cases


def main():
    torch.set_num_threads(1)
    c = load("contract",blob(PRODUCER,DIRECTORY+"contract.py"))
    f = load("fit",blob(PRODUCER,DIRECTORY+"fit.py"))
    run = load("run_pilot",blob(PRODUCER,DIRECTORY+"run_pilot.py"))
    observer_bytes = blob("412d28141023ef8b5328797616217d3c69229bab",
                          "workstreams/experiments/language_minilm_recovery/amp_observer.py")
    assert digest(observer_bytes)==c.FROZEN["amp_observer"]
    observer = load("original_observer",observer_bytes)
    source = {name:digest(blob(PRODUCER,DIRECTORY+name)) for name in run.SOURCE_FILES}
    staged = "ffdc028c77398a70819bbfc01f6b7632ac8d7acc"
    assert all(digest(blob(staged,"handoff/language-small-effect-v1/runner/"+name))==value for name,value in source.items())
    gate_cases = check_gate(run,source,json.loads(blob(PRODUCER,DIRECTORY+"gate-template.json")))
    outcomes, capacities=check_physical(f,observer,c)
    roster=json.loads(blob("139f918c2803b6510c646f822b76e91fe64e1165",
                           "workstreams/tensor_networks/language_small_effect_roster/roster.json"))
    seeds=c.roster_pilot(roster)
    assert len(seeds)==8 and len(roster["confirmation"])==72
    assert set(tuple(r["arm_order"]) for r in seeds)=={(c.KD,c.L2),(c.L2,c.KD)}
    for replacement in (roster["confirmation"][0]["master_seed"],209849,seeds[1]["master_seed"]):
        bad=copy.deepcopy(roster)
        bad["pilot"][0]["master_seed"]=replacement
        expected_rejection(lambda:c.roster_pilot(bad))
    return {"tested_git":PRODUCER,"staged_git":staged,"source_sha256":source,"torch_cpu":torch.__version__,
            "simulated_cpu_adamw_amp_paths":outcomes,"capacity_states":capacities,
            "mutated_grants_refused":gate_cases,"seed_collisions_refused":3,
            "scientific_updates_if_complete":16*c.DOSE,"scientific_fit_targets_if_complete":16*c.TOKENS,
            "evaluation_articles_if_complete":16*28,"evaluation_targets_if_complete":16*c.DEV,
            "active_relation_occurrences_if_complete":8*c.EDGES,"global_physical_limit":c.LIMITS["max_utility_updates"]}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
