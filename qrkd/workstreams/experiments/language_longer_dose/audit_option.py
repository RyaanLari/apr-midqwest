"""Rebuild the optional 127→254 fit suffix and meter it from sealed W2-LU1 receipts."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import zipfile

NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
INPUT = "cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
RETURN = "fcc2b6813c4474941a2841548f150e8861f69775"
PEER = "handoff/language-utility-v1/peer/"
ZIP_SHA = "511b73f6ded9181ec9ea68aa9ad17a1bcd72c655d60e5d141381f152438522a5"
FIT = "07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
TOKENIZER = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
PREFIX = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
FULL = "686e742c076dc2e83a90c3bf9f7d757372d88f03c0fd40a6dcbc51995e12b23f"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
SEED = 209837
PARENT_RUN = "W2-LU1-R1"
ARMS = ("registered_trig_r1", "ordinary_kd")
CWD = Path(__file__).resolve().parents[3]


def require(ok, context):
    if not ok:
        raise ValueError(context)


def git(cwd, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(cwd), *args])


def peer(name):
    return git(CWD, "show", RETURN + ":" + PEER + name)


def decode_lines(blob):
    return [json.loads(line) for line in blob.splitlines()]


def archive():
    binary = peer("native-analysis.zip")
    require(sha256(binary).hexdigest() == ZIP_SHA, "Native returned archive changed.")
    manifest = json.loads(peer("NATIVE-ANALYSIS.json"))
    require(manifest["zip_sha256"] == ZIP_SHA, "Native archive manifest differs.")
    return zipfile.ZipFile(io.BytesIO(binary))


def input_tape(args):
    require(git(args.base_root, "rev-parse", "HEAD").decode().strip() == NATIVE
            and not git(args.base_root, "status", "--porcelain"), "Native checkout must be pinned and clean.")
    require(sha256((args.ledger/"wikitext2.train.jsonl").read_bytes()).hexdigest() == FIT
            and sha256(args.tokenizer.read_bytes()).hexdigest() == TOKENIZER, "Fit/tokenizer changed.")
    for key in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path[:0] = [str(args.base_root/"src"), str(Path(__file__).resolve().parents[1]/"language_utility")]
    from tokenizers import Tokenizer
    from qrkd.comparative_design import digest
    from qrkd.comparative_language import load_lane, schedule_for
    import torch
    from run import training_tape

    torch.set_num_threads(1)
    reg = json.loads((args.base_root/"configs/experiments/base002_registration.json").read_bytes())
    tokens, _, _ = load_lane(args.ledger, "train", Tokenizer.from_file(str(args.tokenizer)), vocab=50257)
    batches, tape, streams = training_tape(tokens, reg, 254)
    owned = [sum(window.owned for window in batch) for batch in batches]
    require((len(tape), sum(owned[:127]), sum(owned), digest(tape[:127]), digest(tape)) ==
            (254, 32976, 65755, PREFIX, FULL), "Doubled-dose fit schedule changed.")
    suffix = tape[127:]
    reference = deepcopy(reg)
    reference["native_training"]["language"]["owned_train_token_floor"] = sum(owned)
    _, native_tape = schedule_for(tokens, reference, SEED)
    require(native_tape["scheduled_windows"] == tape and not torch.cuda.is_initialized(),
            "Native schedule comparison or CPU-only scope failed.")
    populations = Counter(str(row["epoch"]) for batch in suffix for row in batch)
    return owned, streams, {
        "prefix_127_sha256": PREFIX, "new_128_through_254_sha256": digest(suffix), "full_254_sha256": FULL,
        "old_targets_per_arm": sum(owned[:127]), "new_targets_per_arm": sum(owned[127:]), "total_targets_per_arm": sum(owned),
        "suffix_rows_by_epoch": dict(populations), "suffix_train_groups_by_doc_id": len({r["document_id"] for b in suffix for r in b}),
        "first_charge": {"scientific_step": 128, "owned": owned[127], "batch_sha256": digest(suffix[0]), "rows": suffix[0]},
        "last_charge": {"scientific_step": 254, "owned": owned[-1], "batch_sha256": digest(suffix[-1]), "rows": suffix[-1]},
    }


def history(owned, streams):
    index = json.loads(peer("evidence/raw-sha256.json"))
    outer = json.loads(peer("evidence/observer.json"))
    require(outer["exit_code"] == 0 and outer["job_active_processes_at_exit"] == 0
            and outer["native_exit_status"] == "complete", "Original process did not close cleanly.")

    def load_raw(z, name):
        key = PARENT_RUN + "/" + name
        blob = z.read(key)
        require(index[key] == {"bytes": len(blob), "sha256": sha256(blob).hexdigest()}, "Raw native member changed.")
        return blob

    with archive() as z:
        identity = json.loads(load_raw(z, "identity.json"))
        plan = json.loads(load_raw(z, "compiled-plan.json"))
        require(plan["seed"] == SEED and plan["paired_stochastic_streams"] == streams
                and plan["fit_payload_sha256"] == FIT and plan["tokenizer_sha256"] == TOKENIZER
                and plan["development"]["ownership_sha256"] == OWNERS, "Parent fit or evaluation identity differs.")
        require(identity["native_commit"] == NATIVE
                and identity["device"]["name"] == "NVIDIA GeForce RTX 4070 Laptop GPU", "Wrong historical device/source.")
        evaluation = plan["development"]
        articles = sorted(evaluation["articles"], key=lambda row: row["document_id"])
        require(articles == evaluation["articles"] and len(articles) == 28
                and len({a["document_id"] for a in articles}) == 28
                and sum(a["owned_targets"] for a in articles) == 118080, "Evaluation roster differs.")
        metrics = {}
        # Every arm supplies timing for the shared historical residual. Only two arms resume.
        for arm in plan["arm_order"]:
            trace = decode_lines(load_raw(z, f"{arm}/optimizer-steps.jsonl"))
            running = 0
            for position, (row, n) in enumerate(zip(trace, owned[:127], strict=True), 1):
                running += n
                v = row["values"]
                require((row["step"], row["owned_so_far"], v["valid_targets"]) == (position, running, n)
                        and v["optimizer_applied"] and v["scale_before"] == v["scale_after"] == 65536.0,
                        "Original application, tape or AMP trace mismatch.")
            endpoint_name = f"{arm}/endpoint-0127.json"
            endpoint_blob = peer("trials/" + endpoint_name)
            require(sha256(endpoint_blob).hexdigest() == index[PARENT_RUN + "/" + endpoint_name]["sha256"],
                    "Returned endpoint bytes differ from the native inventory.")
            native_endpoint = json.loads(endpoint_blob)
            scoring_s = sum(a["elapsed_wall_s"] for a in native_endpoint["articles"])
            seconds = [row["wall_s"] for row in trace]
            metrics[arm] = {"checkpoint": index[f"{PARENT_RUN}/{arm}/student.latest.pt"],
                            "update_s": sum(seconds), "update_median_s": median(seconds),
                            "last_63_update_scaled_to_127_s": sum(seconds[-63:])*127/63,
                            "development_s": scoring_s, "mean_nll_127": native_endpoint["mean_nll"]}
        require([(plan["arms"][a]["family"], plan["arms"][a]["slot"], plan["arms"][a]["relation_coefficient"])
                 for a in ARMS] == [("trig_r1", 0, .025), ("ordinary_kd", 3, 0)], "Native objective differs.")
    return identity, outer, articles, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-root", "ledger", "tokenizer"):
        parser.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    args = parser.parse_args()
    owned, streams, tape = input_tape(args)
    identity, outer, articles, metrics = history(owned, streams)
    wall = outer["elapsed_process_s"]
    other = wall - sum(v["update_s"] + v["development_s"] for v in metrics.values())
    two_arm_updates = sum(metrics[a]["last_63_update_scaled_to_127_s"] for a in ARMS)
    two_arm_scoring = sum(metrics[a]["development_s"] for a in ARMS)
    parent_bytes = sum(metrics[a]["checkpoint"]["bytes"] for a in ARMS)
    temp = max(metrics[a]["checkpoint"]["bytes"] for a in ARMS)
    receipt = {
        "evidence_category": "read-only feasibility and runtime projection", "eligible_for_dispatch": False,
        "seed": SEED, "native_source_commit": NATIVE, "native_return_commit": RETURN, "native_archive_sha256": ZIP_SHA,
        "public_input_release": INPUT, "fit_payload_sha256": FIT, "tokenizer_sha256": TOKENIZER,
        "actual_historical_identity": identity, "fit_tape": tape, "paired_streams": streams,
        "future_arm_order": ARMS, "historic_127": {a: metrics[a] for a in ARMS},
        "development": {"ownership_sha256": OWNERS, "articles": [{"id": a["document_id"], "owned": a["owned_targets"]}
                         for a in articles], "proposed_new_scoring_targets_total": 2*118080},
        "proposed_pair": {"new_train_attempt_cap": 254, "new_applied_updates_per_arm": 127,
                          "paired_new_training_target_presentations_without_skips": 2*sum(owned[127:]),
                          "suggested_outer_cap_s": 300},
        "wall_s": {"observed_parent_three_arm_total": wall, "observed_parent_shared_and_other_unattributed": other,
                   "forecast_pair_warm_updates": two_arm_updates, "forecast_pair_scoring": two_arm_scoring,
                   "forecast_including_full_parent_residual": two_arm_updates+two_arm_scoring+other},
        "checkpoint_storage_bytes": {"actual_original_pair": parent_bytes, "forecast_additional_two_latest": parent_bytes,
                                     "forecast_one_atomic_temporary": temp, "forecast_additional_peak": parent_bytes+temp},
        "local_model_invocations": 0, "local_gpu_invocations": 0, "local_new_development_scores": 0,
    }
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
