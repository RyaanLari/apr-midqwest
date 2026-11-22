"""Build a fitting-only authority from the signed complete cohort's metadata."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
FIELD = "b669b8441fca32857d9ead68f3f023ccb3d781ce:handoff/language-small-effect-v1/peer/audit/postlock-confirmation-union/"
REVIEW = "a1fcbded91573805b291fc44ea1449108f4e83a0:workstreams/reviewer/language_small_effect/"
LOCK = "babad63:research/protocols/W2-SMALL-R1-C-count-lock.json"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
WITNESS = "837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
KD, R1 = "ordinary_kd", "row_l2_sparse_r1"
FIELDS = (
    "physical_attempts", "scientific_updates", "owned_training_targets",
    "physical_training_target_presentations", "verified_amp_skips", "relation_occurrences",
    "initialization_sha256", "initial_state_sha256", "teacher_sha256", "fit_attempts_sha256", "coefficient",
)


def read(ref, digest):
    raw = subprocess.check_output(["git", "cat-file", "blob", ref], cwd=HERE.parents[2])
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Source bytes changed for {ref}")
    return json.loads(raw)


def build():
    refs = {
        "union": (FIELD + "masked/union.json", "7af8565b83d85eded405f7971f170fced65a45eef2aad0f1e0e4d3a00d77ed4d"),
        "prefix": (FIELD + "masked/prefix.json", "ffe3d440cf1fef9e4f144175f10ee75d11f884e4022d477263679f0c38bb92db"),
        "signature": (REVIEW + "CONFIRMATION_SIGNATURE.json",
                      "c0f2072e27a73758cee16e519aaaddcbb26115b38f4556b2ac9d32092f9131dd"),
        "lock": (LOCK, "1ac2946a8ec3ba43d9058ea12b4336663e435e4449eaabe36c3d5ecfd56f8610"),
        "first_job_status": (FIELD + "first-job/public-status.json",
                             "0619632409e35ecb1bca55d71182d448db4da14744963f6c34ff6c7903d54df6"),
        "recovery_status": (FIELD + "recovery/public-status.json",
                            "da8440b0591def4065ee2122a22a6bf02b6f3048a9a513cb22136164eca742da"),
    }
    d = {k: read(*ref) for k, ref in refs.items()}
    union, signed, pfx, lock = (d[k] for k in ("union", "signature", "prefix", "lock"))
    assert signed["decision"] == "accept_complete_independent_confirmation"
    assert union["distinct_final_arms"] == signed["complete_native_arms_rehashed"] == 22
    assert union["distinct_final_pairs"] == lock["n"] == 11
    out = []
    for cell in union["cells"]:
        index, seed, arm = (cell[k] for k in ("index", "seed", "arm"))
        assert seed == lock["ordered_confirmation_seed_ids"][index-1]
        assert signed["arm_receipt_resources"][f"{index}/{seed}/{arm}"]["complete_sha256"] == cell["complete_sha256"]
        ref = FIELD + f"completions/pair-{index:02d}/{arm}.json"
        observed = read(ref, cell["complete_sha256"])
        assert observed["fit_tape_sha256"] == TAPE and observed["ownership_sha256"] == OWNERS
        assert observed["arm"] == arm and observed["seed"] == seed
        assert observed["owned_training_targets"] == 32976 and observed["scientific_updates"] == 127
        assert (observed["relation_occurrences"], observed["coefficient"]) == ((507,.025) if arm == R1 else (0,0.))
        out.append(dict(index=index, seed=seed, arm=arm, stage=cell["stage"],
                        complete_ref=ref, complete_sha256=cell["complete_sha256"],
                        **{k: observed[k] for k in FIELDS}))
    for i in range(11):
        left, right = out[i*2:i*2+2]
        assert {left["arm"],right["arm"]} == {KD,R1}
        assert left["index"] == right["index"] == i+1 and left["seed"] == right["seed"]
        assert all(left[k] == right[k] for k in ("initialization_sha256","initial_state_sha256","teacher_sha256"))
    assert len({r["fit_attempts_sha256"] for r in out}) == 22
    recovered = next(r for r in out if r["index"] == 11 and r["arm"] == KD)
    assert pfx["recovered_complete_kd_trace_sha256"] == recovered["fit_attempts_sha256"]
    assert pfx["actual_preserved_source_sha256"] == pfx["original_prefix_sha256"] == pfx["actual_recovered_first_31_sha256"]
    return {
        "scope": "signed complete eleven pairs, fitting-only allowlist",
        "sources": {k: {"ref": ref, "sha256": sha} for k,(ref,sha) in refs.items()},
        "witness_sha256": WITNESS,
        "fit_tape_sha256": TAPE,
        "native_training_source_sha256": d["first_job_status"]["source_sha256"]["fit.py"],
        "seed_order": lock["ordered_confirmation_seed_ids"],
        "scientific_updates": union["final_scientific_updates"],
        "owned_fitting_targets": union["fit_owners"],
        "original_job_attempts": d["first_job_status"]["physical_attempts"],
        "recovery_job_new_attempts": d["recovery_status"]["new_physical_attempts"],
        "original_prefix": {
            "sha256": pfx["original_prefix_sha256"], "lines": pfx["original_prefix_raw_line_count"],
            "bytes": pfx["original_bytes"], "owned": pfx["original_prefix_owners"], "seed": pfx["seed"],
            "arm": pfx["arm"],
        },
        "cells": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    body = json.dumps(build(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(body)
