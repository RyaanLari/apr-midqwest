"""Authenticate an externally sanitized CPU2 return against the original score-free job clock."""
from pathlib import Path
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "language_small_effect_blinding"))
from blind import PRIOR, PUBLIC_FIELDS, THRESHOLD_SHA, decode, known, lock, require, sha
from export import validate_public

AUDIT = "handoff/language-small-effect-v1/peer/audit/"
ORIGINAL = "31a0eb59cbbc38afcc5d1327a93ef82d2b8d2734"
FAILED_SHA = "0b4b3a0be6b43490c9c6a60491e93b31f97ed00cf2450033d42a006838325561"
AMENDMENT = "090e76647452418b8ceb420d342822f9118b68dc:workstreams/reviewer/language_small_effect/DECODER_AMENDMENT.json"
AMENDMENT_SHA = "c30d4a72ffdc085366e640b0916ab9f2345138f66684b6774b0d294979230a81"


def blob(ref):
    return subprocess.check_output(["git", "show", ref], cwd=ROOT)


def verify(commit, member, release_sha):
    require(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit))
    require("/" not in member and "\\" not in member and member.endswith(".json"))
    closure = known(blob(commit + ":" + AUDIT + member), release_sha)
    require(set(closure) == PUBLIC_FIELDS)
    original_failure = known(blob(ORIGINAL + ":" + AUDIT + "MASKED-CLOSURE.json"), FAILED_SHA)
    require(original_failure["status"] == "no_selection_incomplete_or_integrity_failure")
    job = decode(blob(ORIGINAL + ":" + AUDIT + "TERMINAL.json"))
    require((job["status"], job["pairs_completed"], job["arms_completed"], job["sealed_scientific_updates"])
            == ("success", 8, 16, 2032))
    signed = known(blob(AMENDMENT), AMENDMENT_SHA)
    require(signed["decision"] == "accepted_single_neighbor_reconciliation_for_existing_escrow")
    board = known(blob("ff526e8:workstreams/reviewer/language_small_effect/thresholds.json"), THRESHOLD_SHA)
    validate_public(closure, board, signed["accepted_five_file_sha256"])
    require(job["elapsed_process_s"] == closure["all_pilot_gpu_wall_s"] == signed["original_elapsed_gpu_s"])
    numeric = lock(closure["sample_sd_nats"], board, job["elapsed_process_s"], PRIOR, 0.)
    require(all(closure[k] == v for k, v in numeric.items()))
    return {"original_job": ORIGINAL, "original_failed_closure_sha256": FAILED_SHA,
            "accepted_amendment_sha256": AMENDMENT_SHA, "return": commit + ":" + AUDIT + member,
            "return_sha256": release_sha, "source_sha256": closure["source_sha256"],
            "escrow_sha256": closure["escrow_sha256"], "verified_public_fields": len(closure),
            "verified_sealed_updates": job["sealed_scientific_updates"],
            "charged_original_physical_s": job["elapsed_process_s"],
            "sample_sd_nats": closure["sample_sd_nats"], "sigma_upper90_nats": closure["sigma_upper90_nats"],
            "status": closure["status"], "confirmation_n": closure["confirmation_n"],
            "remaining_uncommitted_wave_s": closure["remaining_uncommitted_wave_s"],
            "required_confirmation_wall_s": closure["required_confirmation_wall_s"],
            "available_confirmation_wall_s": closure["available_confirmation_wall_s"],
            "private_p8_inputs_read_by_local_check": 0}


if __name__ == "__main__":
    print(json.dumps(verify(*sys.argv[1:]), indent=2))
