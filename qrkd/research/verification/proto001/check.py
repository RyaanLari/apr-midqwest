"""Test a frozen implementation of PROTO-001 on entirely synthetic inputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import tempfile
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from independent import bucket, components, content_key, critical_value, paired_interval

ROOT = Path(__file__).resolve().parents[3]


def source(revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)


def candidate(revision, folder):
    hashes = {}
    for name in ("design.json", "rules.py"):
        data = source(revision, "workstreams/reviewer/proto001/" + name)
        (folder / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    spec = importlib.util.spec_from_file_location("frozen_rules", folder / "rules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, hashes


def allocation_check(mod):
    groups = [content_key(f"synthetic fiction {i}") for i in range(96)]
    rows = [{"id": f"synthetic-{i}", "content": key, "split": "test"} for i, key in enumerate(groups)]
    # Component 0--2 spans test, official train, and given development.
    rows[0].update(provenance=["source:A"])
    rows[1].update(provenance=["source:A", "source:B"], split="train")
    rows[2].update(provenance=["source:B"], split="dev")
    # A separate train/dev collision uses exact content with different identities.
    rows += [{"id": "train-other", "content": groups[5], "split": "train"},
             {"id": "dev-other", "content": groups[5], "split": "dev"},
             {"id": "test-copy", "content": groups[8], "split": "test"}]
    graph = components([(r["content"], tag) for r in rows for tag in r.get("provenance", [None])])
    labels = {}
    for r in rows:
        labels.setdefault(graph[r["content"]], set()).add(r["split"])
    settings = mod.DESIGN["membership"]
    total = selection_count = 0
    for namespace in settings["namespaces"]:
        expected = {}
        for row in rows:
            component = graph[row["content"]]
            splits = labels[component]
            split = row["split"]
            if (split == "test" and len(splits) > 1) or (split == "dev" and "train" in splits):
                lane = "excluded_known_overlap"
            elif split == "test":
                holdout = bucket(settings["official_test_salt"], namespace, component)
                sub = bucket(settings["lane_salt"], namespace, component)
                lane = "rep" if holdout < 4000 else "core" if sub < 6000 else "extension" if sub < 8000 else "transfer"
            elif split == "train" and namespace in ("mnist", "cifar10"):
                lane = "dev" if bucket(settings["train_dev_salt"], namespace, component) >= 9000 else "train"
            else:
                lane = split
            expected[row["id"]] = {"component": component, "lane": lane}
        for seed in (3, 41, 983):
            mixed = list(rows)
            random.Random(seed).shuffle(mixed)
            actual = mod.allocation(namespace, mixed)
            assert actual == expected
            total += len(actual)
        salt = mod.DESIGN["confirmation"]["subset_salt"]
        for lane in ("rep", "core", "extension", "transfer"):
            keys = {r["component"] for r in expected.values() if r["lane"] == lane}
            def rank(key):
                payload = json.dumps([salt, namespace, key], separators=(",", ":")).encode()
                return hashlib.sha256(payload).digest(), key
            for cap in (1, 5, 32):
                desired = set(sorted(keys, key=rank)[:cap])
                ids = set(mod.select_ids(expected, namespace, lane, cap))
                assert ids == {identity for identity, r in expected.items()
                               if r["lane"] == lane and r["component"] in desired}
                selection_count += 1
    return total, selection_count


def intervals(mod):
    design = mod.DESIGN
    seeds = design["confirmation_seeds"]
    assert len(seeds) == len(set(seeds)) == 8
    assert not set(seeds) & (set(design["development_seeds"]) | set(design["bank_seeds"]))
    rep = json.loads((ROOT / "configs/experiments/rep_vision_queue_v1.json").read_text(encoding="utf8"))
    assert not set(seeds) & set(rep["student_seeds"])
    maximum = critical_error = 0.0
    cases = []
    for question, ids in design["confirmation"]["comparison_ids"].items():
        size = len(ids)
        assert size == len(set(ids)) == design["confirmation"]["families"][question]
        critical_error = max(critical_error, abs(critical_value(size) - mod.CRITICAL[size]))
        for ident in ids:
            vision = ident.startswith(("mnist", "cifar10"))
            domain = "vision" if vision else "language"
            margin = Fraction(str(design["endpoints"]["thresholds"][domain]))
            base = Fraction("0.5" if vision else "2.5")
            sign = 1 if vision else -1
            offsets = [("near_negative", [-margin + Fraction(1, 10**9)] * 8),
                       ("negative_boundary", [-margin] * 8), ("positive_boundary", [margin] * 8),
                       ("negative_outside", [-margin - Fraction(1, 10**9)] * 8),
                       ("positive_outside", [margin + Fraction(1, 10**9)] * 8),
                       ("near_positive", [margin - Fraction(1, 10**9)] * 8),
                       ("mixed", [margin * k / 3 for k in (-5,-2,-1,0,1,3,4,7)]),
                       ("lower", [margin * k / 3 for k in (-2,-1,-3,-4,-2,-5,-3,-1)])]
            for case, changes in offsets:
                reference = dict.fromkeys(seeds, float(base))
                values = dict(zip(seeds, [float(base + sign * delta) for delta in changes]))
                actual = mod.compare(question, ident, domain, values, reference)
                mean, lo, hi = paired_interval(changes, size)
                limit = float(margin)
                if lo > limit:
                    decision = "material_benefit"
                elif hi < -limit:
                    decision = "material_harm"
                elif lo >= -limit and hi <= limit:
                    decision = "practical_equivalence"
                else:
                    decision = "excludes_material_benefit" if hi < limit else "unresolved"
                error = max(abs(actual["mean"] - mean),abs(actual["bounds"][0] - lo),
                            abs(actual["bounds"][1] - hi))
                maximum = max(maximum, error)
                cases.append({"id": ident, "fixture": case, "error": error,
                              "actual": actual["decision"], "expected": decision})
    return cases, maximum, critical_error


def run(revision):
    with tempfile.TemporaryDirectory() as folder:
        mod, hashes = candidate(revision, Path(folder))
        membership = mod.DESIGN["membership"]
        close = {key: set() for key in ("official_test_salt", "train_dev_salt", "lane_salt")}
        tested = 0
        for ns in membership["namespaces"]:
            for i in range(8192):
                key = content_key(f"boundary fixture {i}")
                for salt_key in close:
                    salt = membership[salt_key]
                    expected = bucket(salt, ns, key)
                    assert mod.bucket(salt, ns, key) == expected
                    if expected in (3999,4000,5999,6000,7999,8000,8999,9000):
                        close[salt_key].add(expected)
                    tested += 1
        for example in ("e\u0301LAN\t Test", "Straße\n\tWort", " Z\u2003B "):
            assert mod.text_key(example) == content_key(example)
        group_checks, selection_count = allocation_check(mod)
        cases, error, t_error = intervals(mod)
        # Deliberately uneven counts force a difference from averaging batch means.
        assert mod.score("vision", [(1, 1), (2, 9)]) == 0.3
        assert mod.score("language", [(1, 2), (7, 8)]) == 0.8
        bad = [case for case in cases if case["actual"] != case["expected"]]
        return {"source_revision": revision, "source_sha256": hashes, "date_utc": datetime.now(timezone.utc).isoformat(),
                "hash_comparisons": tested, "cutoffs_reached": {k: sorted(v) for k,v in close.items()},
                "component_rows_checked": group_checks, "group_cap_checks": selection_count,
                "interval_cases": len(cases), "max_interval_endpoint_error": error,
                "max_t_critical_error": t_error, "decision_discrepancies": bad,
                "passed": not bad and error <= 1e-9 and t_error <= 1e-8}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = run(args.revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print({k: record[k] for k in ("hash_comparisons", "component_rows_checked", "interval_cases", "passed")},
          "decision discrepancies", len(record["decision_discrepancies"]))
    raise SystemExit(0 if record["passed"] else 1)
