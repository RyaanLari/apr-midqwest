"""Adjudicate only the precommitted direction-free public UTF-8 receipt and separately verified clock."""
import argparse
import hashlib
import json
import math
import re
import subprocess

from reconcile_lock import BOARD_SHA256, reconcile

FIXED = {"schema":"W2-SMALL-R1-P8-masked-variance-v1", "scope":"variance-only fixed 28-article panel",
         "source_sha256":"394f7f281f9ac2d6596face2b1fbf30c56d9627a4fe916e7aaea8ec11492c728",
         "roster_sha256":"a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0",
         "threshold_sha256":BOARD_SHA256, "complete_pairs":8,"complete_arms":16,
         "owners_per_arm":118080,"applied_per_arm":127,"scope_verified":True}
FIELDS = set(FIXED) | {"status","escrow_sha256","sample_sd_nats","sigma_upper90_nats","empirical_zero_sd",
    "n_required_within_cap","confirmation_n","all_pilot_gpu_wall_s","remaining_uncommitted_wave_s",
    "reserved_s_per_confirmatory_pair","required_confirmation_wall_s","available_confirmation_wall_s"}
assert len(FIELDS)==22


def check(masked, prior, outer, active):
    if set(masked)!=FIELDS or any(type(masked[k]) is not type(v) or masked[k]!=v for k,v in FIXED.items()):
        raise ValueError("Invalid masked record identity or schema")
    if not isinstance(masked["escrow_sha256"],str) or not re.fullmatch("[0-9a-f]{64}",masked["escrow_sha256"]):
        raise ValueError("Missing escrow binding")
    if not all(type(x) in (float,int) and math.isfinite(x) and x>=0 for x in (prior,outer,active)):
        raise ValueError("Invalid independent physical accounting")
    if prior<737.7542274000589 or outer<=0 or abs(outer-masked["all_pilot_gpu_wall_s"])>1e-6:
        raise ValueError("Physical budget does not bind the pilot")
    remaining=14400-prior-outer-active
    if abs(remaining-masked["remaining_uncommitted_wave_s"])>1e-6:
        raise ValueError("Any active physical allocation must be deducted first")
    d=reconcile(masked["sample_sd_nats"],masked["all_pilot_gpu_wall_s"],masked["remaining_uncommitted_wave_s"])
    compared=("status","empirical_zero_sd","n_required_within_cap","confirmation_n",
              "reserved_s_per_confirmatory_pair","required_confirmation_wall_s","available_confirmation_wall_s")
    for key in compared:
        if masked[key]!=d[key] or (isinstance(d[key],(int,bool)) and type(masked[key]) is not type(d[key])):
            raise ValueError("Blinded count or reservation disagrees")
    if masked["sigma_upper90_nats"]!=d["upper_sd90"]:
        raise ValueError("The upper dispersion differs from the precommitted bound")
    return {**d,"all_pilot_gpu_wall_s":masked["all_pilot_gpu_wall_s"],
            "remaining_uncommitted_wave_s":masked["remaining_uncommitted_wave_s"],
            "non_pilot_gpu_s":prior, "other_live_reservations_s":active,
            "escrow_sha256":masked["escrow_sha256"]}


def unique(entries):
    data=dict(entries)
    if len(data)!=len(entries): raise ValueError("Duplicate JSON fields")
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("git_blob", help="Exact, confirmed public aggregate file only")
    p.add_argument("--sha",required=True)
    p.add_argument("--non-pilot-gpu-s",required=True,type=float)
    p.add_argument("--outer-gpu-s",required=True,type=float)
    p.add_argument("--other-reserved-s",required=True,type=float)
    a=p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}:[A-Za-z0-9_./-]+",a.git_blob): p.error("An immutable local Git object is required")
    raw=subprocess.check_output(["git","show",a.git_blob])
    if hashlib.sha256(raw).hexdigest()!=a.sha: p.error("Masked receipt digest disagrees")
    data=check(json.loads(raw,object_pairs_hook=unique),a.non_pilot_gpu_s,a.outer_gpu_s,a.other_reserved_s)
    output={"execution_id":"W2-SMALL-R1-P8","stage":"masked_variance_decision",
            "reviewer_id":"01a20188-c71a-7c51-9938-ddccdca93cd0","pilot_blind_receipt_sha256":a.sha,
            "masked_git_receipt":a.git_blob,"no_pilot_scores_accessed":True,
            "primary_estimand":"Mean normalized-row-L2 minus ordinary NLL over fresh paired seeds, fixed data and articles",
            **data}
    print(json.dumps(output,indent=2,allow_nan=False))
