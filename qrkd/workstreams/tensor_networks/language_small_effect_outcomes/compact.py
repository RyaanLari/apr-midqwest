"""Run at the custodian after the final count/closure, with original hashed native JSON."""
import argparse
import math
from pathlib import Path
import sys
from reduce import (CAND, KD, OWNERS, REFERENCE, ROSTER, TAPE, TEACHER, digest, json,
                    known, number, original_decision, public, require, validate_lock, validate_pack)


def near(a,b):
    return math.isclose(number(a), b, rel_tol=4e-14, abs_tol=2e-12)


def article_value(row, expected):
    item = row["per_article"]
    doc, = item["documents"]
    require(row["article_id"] == doc["id"] == expected["id"] and
            row["dev_ids_sha256"] == expected["ids"] == OWNERS and
            item["valid_tokens"] == doc["owned_targets"] == expected["owned"] and
            item["owned_key_sha256"] == expected["keys"], "Article/panel owner identity mismatch")
    require(item["nll_precision"] == "float64" and
            item["attention_execution"] == "independent right-padded public causal rows",
            "Unregistered scoring precision or context")
    nll = number(item["total_nll"])
    require(near(doc["nll_sum"], nll) and near(item["mean_nll"], nll / expected["owned"])
            and near(item["perplexity"], math.exp(nll / expected["owned"])),
            "Article totals/means disagree")
    return nll


def compact_arm(directory, name, seal, articles):
    complete_sha = seal["arm_complete_sha256"][name]
    arm = known(directory/"complete.json", complete_sha)
    label = "seed-{}/{}".format(seal["seed"], name)
    require((arm["arm"],arm["seed"],arm["label"],arm["coefficient"]) ==
            (name,seal["seed"],label,.025 if name == CAND else 0.), "Wrong arm or intervention")
    require((arm["scientific_updates"],arm["owned_training_targets"],arm["relation_occurrences"],
             arm["owned_development_targets"]) == (127,32976,507 if name == CAND else 0,118080),
            "Arm fit dose or scored denominator differs")
    require(arm["initialization_sha256"] == seal["initialization_sha256"] and
            arm["teacher_sha256"] == seal["teacher_sha256"] == TEACHER and
            arm["fit_tape_sha256"] == seal["fit_tape_sha256"] == TAPE and
            arm["ownership_sha256"] == seal["development_ownership_sha256"] == OWNERS,
            "Unpaired initialization, teacher, tape or panel")
    attempts, skips = arm["physical_attempts"], arm["verified_amp_skips"]
    require(type(skips) is int and skips >= 0 and attempts == 127 + skips,
            "Unreconciled physical attempts")
    ep = known(directory/"endpoint-0127.json",arm["endpoint_sha256"])
    require((ep["arm"],ep["step"],ep["owned_targets"]) == (label,127,118080),
            "Wrong native endpoint")
    sums = []
    for index,(row,h,expected) in enumerate(zip(ep["articles"],arm["article_sha256"],articles,
                                                 strict=True)):
        side = known(directory/"dev-step-0127"/f"article-{index:02d}.json",h)
        require(side == row, "Sidecar and endpoint differ")
        sums.append(article_value(row,expected))
    mean = math.fsum(sums)/118080
    require(near(ep["nll_sum"],math.fsum(sums)) and near(ep["mean_nll"],mean) and
            near(ep["perplexity"],math.exp(mean)), "Native NLL or perplexity disagrees")
    return {"complete_sha256":complete_sha,"endpoint_sha256":arm["endpoint_sha256"],
            "article_nll_sums":sums,"physical_attempts":attempts,
            "physical_training_target_presentations":arm["physical_training_target_presentations"]}


def compact(manifest, stage, count, roster, articles, base):
    require(manifest["stage"] == stage, "Manifest stage differs")
    expected = roster[stage][:8 if stage == "pilot" else count]
    pairs, status_hashes, closing_hashes = [], [], []
    for chunk in manifest["chunks"]:
        status = known(base/chunk["status"],chunk["status_sha256"])
        status_hashes.append(chunk["status_sha256"])
        require(status["status"] == "complete", "Unclosed native run")
        if stage == "pilot":
            records = status["pairs"]
            require(status["pairs_completed"] == len(records) and status["arms_completed"] == 2*len(records),
                    "Partial pilot status")
            expected_attempts = status["physical_attempts_precharged"]
            expected_score_count = status["development_targets_precharged"]
        else:
            closing_sha = status["cohort_commitment_sha256"]
            records = known(base/chunk["escrow"]/"closing-index.json",closing_sha)
            closing_hashes.append(closing_sha)
            require(status["locked_n"] == count == status["pairs_closed"] == len(records)
                    and status["arms_closed"] == 2*count, "Confirmation closing index count differs")
            expected_attempts = status["physical_attempts"]
            expected_score_count = status["score_targets"]
        chunk_attempts = 0
        for record in records:
            require(len(pairs) < len(expected), "Surplus native pair")
            spec = expected[len(pairs)]
            seed = spec["master_seed"]
            require(record["seed"] == seed, "Native order/locked roster mismatch")
            path = base/chunk["escrow"]/f"seed-{seed}"
            seal = known(path/"seal.json",record["seal_sha256"])
            require((seal["index"],seal["seed"],seal["arm_order"]) ==
                    (spec["index"],seed,spec["arm_order"]), "Seal assignment differs")
            known(path/"initial-state.json",seal["paired_initial_state_sha256"])
            arms = {name:compact_arm(path/name, name, seal, articles) for name in spec["arm_order"]}
            pair_attempts = sum(arm["physical_attempts"] for arm in arms.values())
            if stage == "confirmation":
                require(record["index"] == spec["index"] and record["physical_attempts"] == pair_attempts,
                        "Confirmation closing index ordinal or physical attempts differ")
            chunk_attempts += pair_attempts
            pairs.append({"master_seed":seed,"index":spec["index"],"arm_order":spec["arm_order"],
                "initialization_sha256":seal["initialization_sha256"],"teacher_sha256":TEACHER,
                "seal_sha256":record["seal_sha256"],"arms":arms})
        require(expected_attempts == chunk_attempts and expected_score_count == len(records)*2*118080,
                "Terminal physical attempts or development targets disagree")
    jobs = []
    for job in manifest["jobs"]:
        value = known(base/job["outer"],job["outer_sha256"])
        require(job["seconds_path"] and all(isinstance(k,str) for k in job["seconds_path"]),
                "Seconds field path required")
        for key in job["seconds_path"]:
            value = value[key]
        jobs.append({"allocation_id":job["allocation_id"],"outer_sha256":job["outer_sha256"],
                     "outer_wall_s":number(value)})
    pack = {"stage":stage,"roster_sha256":ROSTER,"owner_reference_sha256":REFERENCE,
            "tape_sha256":TAPE,"source_status_sha256":status_hashes,"closing_index_sha256":closing_hashes,
            "pairs":pairs,"jobs":jobs}
    validate_pack(pack,stage,roster,articles,count)
    return pack


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock",type=Path,required=True)
    ap.add_argument("--lock-sha256",required=True)
    ap.add_argument("--stage",choices=("pilot","confirmation"),required=True)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--manifest-sha256",required=True)
    args = ap.parse_args()
    roster, articles = public()
    lock = known(args.lock,args.lock_sha256)
    count = validate_lock(lock,roster)
    original_decision(lock)
    require(count or args.stage == "pilot", "No confirmation was locked")
    manifest = known(args.manifest,args.manifest_sha256)
    pack = compact(manifest,args.stage,count,roster,articles,args.manifest.parent)
    pack["manifest_sha256"] = args.manifest_sha256
    pack["lock_sha256"] = args.lock_sha256
    # Write UTF-8 JSON bytes directly on every platform, including Windows.
    sys.stdout.buffer.write((json.dumps(pack,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
