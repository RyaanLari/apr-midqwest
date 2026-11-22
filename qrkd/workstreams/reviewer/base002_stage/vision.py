"""Recompute the full MNIST development menu, pairing, cost and selected image predictions."""
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def key(x):
    return hashlib.sha256(
        json.dumps(
            x, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clos(x, y, t=1e-8):
    assert abs(x - y) < t, (x, y)


def ratio(x, y):
    return max(x, y) / min(x, y)


def main(can):
    art = can / "artifacts"
    root = art / "base002-vision-d1-20261122"
    saved = read(root / "retained-artifacts.sha256.json")
    for f, v in saved["files"].items():
        p = root / f
        assert p.stat().st_size == v["bytes"] and sha(p) == v["sha256"]
    assert len(saved["files"]) == 881
    d = read(Path("workstreams/reviewer/proto001/design.json"))
    p = d["trial_policy"]
    seeds = d["development_seeds"]
    kd, r1, trig, hs = "ordinary_kd", "dense_fidelity_r1", "trig_r1", "first_wire_hs_r1"
    groups = {
        "C01-KD": [(kd, i) for i in range(6)],
        "C01-R1": [(r1, i) for i in range(6)],
        "C02-classical": [(f, i) for f in ("linear", trig) for i in range(3)],
        "C02-quantum": [(f, i) for f in (r1, hs) for i in range(3)],
    }
    allfam = [kd] + p["generic_families"] + p["quantum_families"]
    rosters = read(art / "proto001-group-ledger-v1/vision/mnist.selected.json")
    fit = set(rosters["train"])
    dev = rosters["dev"]
    assert len(fit) == 8192 and len(set(dev)) == 2048 and fit.isdisjoint(dev)
    teacher = read(root / "teacher-receipt.json")
    prep = read(root / "prepared-inputs.json")
    cal = read(root / "training-only-calibration.json")
    assert all(
        len(a) == 8192 and set(a) == fit
        for a in read(root / "teacher-plan.json")["ordered_rows_by_epoch"]
    )
    assert sha(root / "teacher.pt") == teacher["checkpoint_sha256"]
    source_hash = prep["inputs"]["id_hashes"]
    assert source_hash == {s: key(rosters[s]) for s in ("train", "dev")}
    by = {}
    schedules = {}
    result = {}
    raw_paths = {}
    failed = []
    hist = {}
    observed_init = {}
    for phase in ("trial", "compute"):
        plan = read(root / "registered-queues.json")[phase]
        expected = {
            (g, f, slot, seed)
            for g, menu in (
                groups
                if phase == "compute"
                else {
                    "development": [(f, slot) for f in allfam for slot in range(6)]
                    + [("task_only", 0), ("rkd_distance_angle", 0)]
                }
            ).items()
            for f, slot in menu
            for seed in seeds
        }
        assert len(plan) == len(expected) == (160 if phase == "trial" else 48)
        queue_keys = [(u["group"], u["family"], u["slot"], u["seed"]) for u in plan]
        assert set(queue_keys) == expected
        if phase == "compute":
            for g, menu in groups.items():
                assert [
                    (f, k) for a, f, k, s in queue_keys if a == g and s == seeds[0]
                ] == [menu[i] for i in p["compute"]["order"]]
        jobs = {}
        phase_cost = defaultdict(lambda: defaultdict(float))
        attempt_steps = 0
        failtime = 0
        for spec in plan:
            id = spec["job_id"]
            path = root / phase / id
            mainrec = read(path / "receipt.json")
            rows = [mainrec]
            old = mainrec
            if mainrec["status"] == "failed":
                retry = list(path.glob("retry-*/receipt.json"))
                assert len(retry) == 1
                path = retry[0].parent
                rows.append(read(retry[0]))
                failed.append((id, old["steps"], old["active_wall_s"]))
                failtime += old["active_wall_s"]
                assert ("calibration_ridge" in old["error"] and old["steps"] == 0) or (
                    "WinError" in old["error"] and old["steps"] == 33
                )
            u = rows[-1]
            t = u["trial"]
            g, f, k, s = t["group"], t["family"], t["slot"], t["seed"]
            assert all(
                z["trial"] == {n: v for n, v in spec.items() if n != "job_id"}
                for z in rows
            )
            if f == kd:
                coeff, scale, temp, beta = (
                    0,
                    1,
                    p["kd_configs"][k]["T"],
                    p["kd_configs"][k]["kd"],
                )
            elif f in ("task_only", "rkd_distance_angle"):
                coeff, scale, temp, beta = 0, 1, 2, 0 if f == "task_only" else 0.5
            else:
                coeff, scale, temp, beta = (
                    p["relation_configs"][k]["lambda"],
                    p["relation_configs"][k]["scale"],
                    2,
                    0.5,
                )
            assert (
                t["relation_coefficient"],
                t["scale"],
                t["temperature"],
                t["beta"],
            ) == (coeff, scale, temp, beta)
            assert (
                u["status"] == "complete"
                and u["steps"] == 128
                and u["input_ids_sha256"] == source_hash
                and u["teacher_sha256"] == teacher["model_sha256"]
            )
            assert u["runtime"]["threads"] == 1 and u["runtime"]["logical_cpu"] == 3
            setup = read(path / "setup.json")
            tape = setup["paired_schedule"]
            assert key(tape["steps"]) == tape["hash"]
            assert (
                schedules.setdefault(s, tape["hash"]) == tape["hash"]
                and observed_init.setdefault(s, setup["setup"]["initialization_sha256"])
                == setup["setup"]["initialization_sha256"]
            )
            if s not in hist:
                shuffled = sorted(fit)
                rng = random.Random(
                    int(key(["BASE-002-D1", s, "batch-order", 0])[:16], 16)
                )
                rng.shuffle(shuffled)
                assert [i for step in tape["steps"] for i in step["ids"]] == shuffled[
                    :2048
                ]
                for b in tape["steps"]:
                    assert (
                        len(set(b["ids"])) == 16
                        and len(b["tuples"]["quantum"])
                        == len({tuple(v) for v in b["tuples"]["quantum"]})
                        == 8
                    )
                    assert all(
                        0 <= i < 4 and 0 <= j < 4 for i, j in b["tuples"]["quantum"]
                    )
                hist[s] = True
            prog = lines(path / "progress.jsonl")
            assert [v["step"] for v in prog] == list(range(1, 129))
            assert all(q["examples"] == 16 for q in prog)
            expected_saves = (
                list(range(1, 129)) if phase == "compute" else [32, 64, 96, 128]
            )
            assert [
                q["step"] for q in prog if q["checkpoint_written"]
            ] == expected_saves
            for event in prog:
                losses = event["losses"]
                objective = (
                    (1 - beta) * losses["task"]
                    + beta * losses.get("output_kd", 0)
                    + coeff * losses.get("relation", 0)
                    + 0.1 * (losses.get("rkd_distance", 0) + losses.get("rkd_angle", 0))
                )
                clos(objective, losses["objective"], 2e-6)
            ev = u["development"]
            assert (
                ev["examples"] == 2048
                and ev["development_ids_sha256"] == source_hash["dev"]
                and ev["accuracy"] == ev["correct"] / 2048
            )
            assert sha(path / "student.latest.pt") == u["checkpoint_sha256"]
            jobs[g, f, k, s] = ev["correct"]
            raw_paths[phase, g, f, k, s] = path
            if phase == "trial" and f in (r1, trig):
                by[f, k, s] = (prog, u["end_model_sha256"])
            for z in rows:
                attempt_steps += z["steps"]
                phase_cost[g]["all"] += z["active_wall_s"]
                phase_cost[g][s] += z["current_attempt_model_wall_s"]
        # Charge each phase's inputs, model preparation, representative calibration, and every launcher reload exactly once per standalone treatment.
        logs = [
            root / (phase + "-process-cost.jsonl"),
            root
            / (
                "feature-match-retry-process-cost.jsonl"
                if phase == "trial"
                else "compute-retry-process-cost.jsonl"
            ),
        ]
        shared = (
            prep["loading_wall_s"]
            + teacher["active_wall_s"]
            + cal["active_wall_s"]
            + read(root / "calibration-device.json")["load_cost"]["wall_s"]
            + sum(v["wall_s"] for f in logs for v in lines(f))
        )

        def pick(g, menu):
            arm = "development" if phase == "trial" else g
            ranked = []
            for f, k in menu:
                hits = [jobs[arm, f, k, s] for s in seeds]
                ranked.append((-sum(hits), k, f, hits))
            points, k, f, hits = min(ranked)
            return {"family": f, "slot": k, "hits": hits, "mean": -points / 4096}

        winners = {g: pick(g, menu) for g, menu in groups.items()}
        effects = {
            q: [a - b for a, b in zip(winners[b]["hits"], winners[a]["hits"])]
            for q, a, b in (
                ("C01", "C01-KD", "C01-R1"),
                ("C02", "C02-classical", "C02-quantum"),
            )
        }
        assert effects == {"C01": [9, -30], "C02": [1, 22]}
        stats = {
            "winners": winners,
            "paired_net_correct": effects,
            "attempted_steps": attempt_steps,
            "shared_wall_s": shared,
            "complete_measured_wall_s": shared
            + sum(v["all"] for v in phase_cost.values()),
            "failed_wall_s": failtime,
        }
        if phase == "trial":
            for name, arr in (
                ("generic", p["generic_families"]),
                ("quantum", p["quantum_families"]),
            ):
                stats[name] = pick(
                    "development", [(f, k) for f in arr for k in range(6)]
                )
        else:
            stats["groups"] = {
                g: {
                    "cold_wall": shared + v["all"],
                    "seed_model_s": [v[s] for s in seeds],
                }
                for g, v in phase_cost.items()
            }
            comparison = {}
            for q, a, b in (
                ("C01", "C01-KD", "C01-R1"),
                ("C02", "C02-classical", "C02-quantum"),
            ):
                x, y = stats["groups"][a], stats["groups"][b]
                ratios = [
                    ratio(u, v) for u, v in zip(x["seed_model_s"], y["seed_model_s"])
                ] + [ratio(x["cold_wall"], y["cold_wall"])]
                assert max(ratios) > 1.05 and max(x["cold_wall"], y["cold_wall"]) < 1800
                comparison[q] = {
                    "seed_ratios": ratios[:2],
                    "aggregate": ratios[2],
                    "strict_match": False,
                }
            stats["budget"] = comparison
        result[phase] = stats
    assert len(failed) == 13
    delta = 0
    clock_same = 0
    for k in range(6):
        for s in seeds:
            (a, w), (b, v) = by[r1, k, s], by[trig, k, s]
            clock_same += int(w == v)
            delta = max(
                delta,
                max(
                    abs(x["losses"]["objective"] - y["losses"]["objective"])
                    for x, y in zip(a, b)
                ),
            )
            assert (
                read(raw_paths["trial", "development", r1, k, s] / "receipt.json")[
                    "development"
                ]["correct"]
                == read(raw_paths["trial", "development", trig, k, s] / "receipt.json")[
                    "development"
                ]["correct"]
            )
    result["same_kernel"] = {
        "matched_steps": 1536,
        "max_objective_difference": delta,
        "identical_final_tensor_hashes": clock_same,
    }
    # Re-score each distinct selected checkpoint (both phases and seeds) from local raw development pixels and labels.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(can / "src"))
    from qrkd.vision_models import build_vision_model

    raw = can / "data/vision/MNIST/raw"
    pix = np.memmap(
        raw / "train-images-idx3-ubyte", "u1", "r", offset=16, shape=(60000, 28, 28)
    )
    labels = np.memmap(
        raw / "train-labels-idx1-ubyte", "u1", "r", offset=8, shape=(60000,)
    )
    x = torch.from_numpy(pix[dev].astype("f4") / 255).unsqueeze(1)
    y = torch.from_numpy(labels[dev].copy()).long()
    verified = 0
    mismatched_label_effect = []
    checkpoint_hashes = set()
    for phase in ("trial", "compute"):
        for group, win in result[phase]["winners"].items():
            for seed, expect in zip(seeds, win["hits"]):
                path = raw_paths[
                    phase,
                    group if phase == "compute" else "development",
                    win["family"],
                    win["slot"],
                    seed,
                ]
                cp = torch.load(
                    path / "student.latest.pt", map_location="cpu", weights_only=True
                )
                assert cp["step"] == 128
                model = build_vision_model("mnist", "student").eval()
                model.load_state_dict(cp["student"])
                with torch.no_grad():
                    logits = torch.cat([model(batch) for batch in x.split(64)])
                correct = int((logits.argmax(1) == y).sum())
                noise = int((logits.argmax(1) == y.roll(1)).sum())
                assert correct == expect and correct != noise
                mismatched_label_effect.append(correct - noise)
                verified += 1
                checkpoint_hashes.add(sha(path / "student.latest.pt"))
    result["selected_endpoint_rescores"] = {
        "n": verified,
        "distinct_checkpoint_archives": len(checkpoint_hashes),
        "min_correct_minus_rolled_labels": min(mismatched_label_effect),
    }
    result["failures"] = failed
    result["paired_tapes"] = schedules
    result["protected_access"] = False
    return result


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
