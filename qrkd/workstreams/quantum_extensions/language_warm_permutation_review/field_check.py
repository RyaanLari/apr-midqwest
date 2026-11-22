"""Read a fitting-only bank receipt. No model, optimizer, endpoint or third-party imports."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WIT = "e4ec6c1:workstreams/tensor_networks/language_warm_suffix/full-suffix.json"
GRAM = "043822603230d0141cc9ed166b3e53ca74cac868:handoff/language-minilm-v1/peer/w2-warm-teacher-id/native/gram.json"


def read_git(key):
    return subprocess.check_output(["git", "show", key], cwd=ROOT)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def bits(values):
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Invalid target fidelity")
    data = struct.pack("<" + "f" * len(values), *values)
    if list(struct.unpack("<" + "f" * len(values), data)) != values:
        raise ValueError("JSON target is not the exact binary32 payload")
    return data


def summarize(payload, expected_hash):
    assert sha(payload) == expected_hash
    bank = json.loads(payload)
    original = (HERE / "map.json").read_bytes()
    assert sha(original) == "205f9dce959c9f83bc672b7b394a6a53f537966b6c012584dd137c3e964d2846"
    pairs = json.loads(original)["ordered_step_and_donor"]
    rows = bank["rows"]
    assert [(r["step"],r["donor_step"]) for r in rows] == [tuple(x) for x in pairs]
    source_witness = read_git(WIT)
    assert sha(source_witness) == "19bc3634447b228ada8a3068d0274d42aa00b6aa7a959e4439082f542dc33458"
    witnesses = {r["step"]: r for r in json.loads(source_witness)["rows"]}
    streams = [[], []]
    diff = []
    n_changed = 0
    squares = []
    entered = {r["step"]: r["aligned_values"] for r in rows}
    for r in rows:
        step, donor = r["step"], r["donor_step"]
        true, displaced = r["aligned_values"], r["displaced_values"]
        w = witnesses[step]
        first = w["four_B1_rows"][0]
        assert (r["article_id"], r["first_B1_start"], r["first_B1_end"]) == (first["document_id"], first["start"], first["end"])
        assert r["batch_sha256"] == w["batch_sha256"] and r["relation_sha256"] == w["relation_sha256"]
        assert r["pair_indices"] == w["ordered_valid_pair_indices"]
        assert bits(displaced) == bits(entered[donor] if donor is not None else [])
        assert r["pair_occurrences"] == len(true) == len(displaced) == len(r["pair_indices"])
        for side, vector in enumerate([true, displaced]):
            packed = bits(vector)
            if vector:
                assert len(vector) == 4 and packed[0:4] == packed[8:12]
            assert sha(packed) == r[["aligned_sha256", "displaced_sha256"][side]]
            streams[side].append(packed)
        if true:
            n_changed += bits(true) != bits(displaced)
            for s, t in zip(true, displaced, strict=True):
                diff.append(t - s)
                squares.append((t - s)**2)
    assert Counter(streams[0]) == Counter(streams[1])
    for i in range(4):
        assert Counter(v[4*i:4*i+4] for v in streams[0] if v) == Counter(v[4*i:4*i+4] for v in streams[1] if v)
    assert all(sha(b"".join(streams[k])) == bank[name] for k, name in enumerate(["aligned_stream_sha256", "displaced_stream_sha256"]))
    assert n_changed == bank["changed_vectors"] and len(diff) == 504
    assert math.fsum(diff) == 0
    gram_bytes = read_git(GRAM)
    assert sha(gram_bytes) == "d02f2621dedf55678b62a82477bcbf079a9e1b19d108597d12f01326de2f72f4"
    diagnostics = []
    for a in json.loads(gram_bytes)["anchors"]:
        r = rows[a["anchor_step"] - 128]
        assert (r["step"],r["batch_sha256"]) == (a["anchor_step"],a["batch_sha256"])
        # Treat four vectors as columns of a matrix G; use the quadratic form on its small Gram.
        H = a["gram"]
        x = a["student"]
        def coeff(v):
            return [0, 2*(x[0]-v[0]), x[1]-v[1], x[2]-v[3]]
        def form(u,v):
            return math.fsum(u[i]*v[j]*H[i][j] for i in range(4) for j in range(4))
        def norm(v):
            return math.sqrt(form(v,v))
        aligned = coeff(r["aligned_values"])
        displaced = coeff(r["displaced_values"])
        base = [1,0,0,0]
        delta = [y-z for y,z in zip(displaced,aligned)]
        def signed(v):
            scale = norm(v)*norm(base)
            return dict(ratio=norm(v)/norm(base), cosine=form(v,base)/scale if scale else None)
        scale = norm(aligned)*norm(displaced)
        diagnostics.append(dict(step=r["step"], donor=r["donor_step"], aligned=signed(aligned),
                                displaced=signed(displaced), difference_over_base=norm(delta)/norm(base),
                                between=form(aligned,displaced)/scale if scale else None,
                                opposite_score_coefficient_signs=sum(i*j<0 for i,j in zip(aligned,displaced))))
    return dict(source_sha256=sha(payload), gram_sha256=sha(gram_bytes), active=126, empty=164,
                changed_vectors=n_changed, occurrence_difference_signs=[sum(d<0 for d in diff),sum(d==0 for d in diff),sum(d>0 for d in diff)],
                occurrence_difference_rms=math.sqrt(math.fsum(squares)/len(diff)), occurrence_difference_max_abs=max(map(abs,diff)),
                total_signed_target_change=math.fsum(diff), all_504_fp32_slots_agree=True,
                historical_cpu_student_gram_with_native_teacher_targets=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path, help="Only the native target-bank JSON receipt")
    parser.add_argument("sha256", help="Independent liaison-provided digest for its exact bytes")
    args = parser.parse_args()
    print(json.dumps(summarize(args.bank.read_bytes(), args.sha256), indent=2, allow_nan=False))
