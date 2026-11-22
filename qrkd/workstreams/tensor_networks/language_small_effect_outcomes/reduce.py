"""Post-lock paired reductions. SCORE IO takes place only after validate_lock on the CLI."""
import argparse
from fractions import Fraction
import hashlib
import importlib
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KD, CAND = "ordinary_kd", "row_l2_sparse_r1"
TEACHER = "50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
ROSTER = "a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
REFERENCE = "0572461a498bf63319b73dbccc7898cf98ad1c932f5e92c85a4fc8c7bb0efdcf"
INF = "a70d076026afb3825f3debc8d37261defd576e60242d3f76e4da17817deceeee"
DEC = "5db4c8536061fd24e61b8c5b2cf39089385e697de9a95cdf09b23ff06fce5f0b"
TAPE_FILE = "c3050b6a7bcb9aef5387f56fedc25e0561d389dd810d3af120955e19d2751e84"
BATCH_OWNERS = (195,202,242,249,251,256,258,286,287,301,312,319)
RETRY_CHARGES = [{sum(seq) for seq in combinations_with_replacement(BATCH_OWNERS,k)} for k in range(4)]
EXCLUDE = {"wikitext2:dev:row3141", "wikitext2:dev:row3266"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Invalid SHA256")
    return value


def decode(raw):
    def unique(fields):
        obj = dict(fields)
        require(len(obj) == len(fields), "Duplicate JSON key")
        return obj
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda word: require(False, "Invalid number " + word))


def known(path, expected):
    raw = Path(path).read_bytes()
    require(sha(raw) == digest(expected), "File digest differs for " + str(path))
    return decode(raw)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "Nonfinite or negative input")
    return float(value)


def public():
    roster = known(HERE.parent / "language_small_effect_roster" / "roster.json", ROSTER)
    ref_path = "workstreams/quantum_extensions/language_small_effect_blinding/reference.json"
    local = ROOT / ref_path
    raw = local.read_bytes() if local.is_file() and sha(local.read_bytes()) == REFERENCE else subprocess.check_output(["git", "show",
        "7d1eab40e62fea0f35bef531a918775f1fbcd098:" + ref_path], cwd=ROOT)
    require(sha(raw) == REFERENCE, "Article reference digest differs")
    ref = decode(raw)
    require(ref["owner"] == OWNERS and ref["tape"] == TAPE, "Registration mismatch")
    tape = known(HERE.parent / "language_small_effect_roster" / "tape.json", TAPE_FILE)
    require(tape["fixed_tape_sha256"] == TAPE and tuple(sorted({v["owned_targets"] for v in tape["rows"]}))
            == BATCH_OWNERS, "Native retry-target support differs")
    return roster, ref["articles"]


def validate_lock(record, roster):
    count = record["confirmation_n"]
    require(type(count) is int and (count == 0 or 8 <= count <= 72), "Invalid locked count")
    require(record["status"] == ("confirmation_count_locked" if count else "infeasibility_locked"),
            "A final count/infeasibility lock is required")
    require(isinstance(record["decision_ref"], str) and
            re.fullmatch(r"[0-9a-f]{40}:.+", record["decision_ref"]), "Original lock Git reference required")
    digest(record["decision_sha256"])
    require(record["roster_sha256"] == ROSTER and record["confirmation_seeds"] ==
            [r["master_seed"] for r in roster["confirmation"][:count]], "Locked roster prefix differs")
    return count


def original_decision(record, raw=None):
    """Verify that the count was copied from the exact independent Git decision."""
    if raw is None:
        raw = subprocess.check_output(["git","show",record["decision_ref"]], cwd=ROOT)
    require(sha(raw) == record["decision_sha256"], "Original decision byte checksum differs")
    value = decode(raw)
    if record["confirmation_n"]:
        require(value["status"] == "locked_feasible" and value["fixed_before_outcome_unblinding"] is True
                and value["no_pilot_scores_accessed"] is True and value["ordered_confirmation_seed_ids"]
                == record["confirmation_seeds"], "Original signed confirmation commitment differs")
    require(record["count_path"] and all(isinstance(k,str) for k in record["count_path"]),
            "Source decision count field path required")
    for key in record["count_path"]:
        value = value[key]
    require(type(value) is int and value == record["confirmation_n"], "Wrong original count")


def fractions(pair, arm):
    return [Fraction.from_float(number(x)) for x in pair["arms"][arm]["article_nll_sums"]]


def validate_pack(pack, stage, roster, articles, count):
    expected = roster[stage][:8 if stage == "pilot" else count]
    require(expected and pack["stage"] == stage and pack["roster_sha256"] == ROSTER
            and pack["owner_reference_sha256"] == REFERENCE and pack["tape_sha256"] == TAPE,
            "Stage missing or wrong metadata")
    require(len(pack["pairs"]) == len(expected), "Incomplete or surplus paired roster")
    seen = set()
    for row, pair in zip(expected, pack["pairs"], strict=True):
        require((pair["master_seed"], pair["index"], pair["arm_order"]) ==
                (row["master_seed"], row["index"], row["arm_order"]), "Pair identity/order differs")
        require(set(pair["arms"]) == {KD,CAND} and pair["teacher_sha256"] == TEACHER,
                "Arms or teacher differ")
        digest(pair["seal_sha256"])
        init = digest(pair["initialization_sha256"])
        require(init not in seen, "Repeated student initialization")
        seen.add(init)
        for arm in (KD, CAND):
            item = pair["arms"][arm]
            for key in ("complete_sha256", "endpoint_sha256"):
                digest(item[key])
            require(len(fractions(pair, arm)) == len(articles) == 28, "Wrong number of NLL sums")
            attempts = item["physical_attempts"]
            physical = item["physical_training_target_presentations"]
            require(type(attempts) is int and 127 <= attempts <= 130 and type(physical) is int
                    and physical-32976 in RETRY_CHARGES[attempts-127], "Bad physical fit accounting")
    require(len(pack["source_status_sha256"]) >= 1, "Missing source status seals")
    closures = pack["closing_index_sha256"]
    require(len(closures) == (len(pack["source_status_sha256"]) if stage=="confirmation" else 0),
            "Missing or unexpected native closing-index commitment")
    for h in [*pack["source_status_sha256"],*closures]:
        digest(h)


def reviewer_inference(directory):
    paths = [directory / "decision.py", directory / "inference.py"]
    for path, expected in zip(paths, [DEC, INF], strict=True):
        require(sha(path.read_bytes()) == expected, "Unregistered inference code " + str(path))
    sys.path.insert(0, str(directory.resolve()))
    try:
        for name, path in zip(("decision", "inference"), paths, strict=True):
            module = importlib.import_module(name)
            require(Path(module.__file__).resolve() == path.resolve(), "Wrong loaded reviewer module")
        return module.summarize
    finally:
        sys.path.pop(0)


def reduce_stage(pack, articles, summarize=None):
    seeds = [p["master_seed"] for p in pack["pairs"]]
    arrays = [(fractions(p,KD), fractions(p,CAND)) for p in pack["pairs"]]
    all_rows = list(range(len(articles)))
    fixed = [j for j in all_rows if articles[j]["id"] not in EXCLUDE]
    require(len(fixed) == 26 and sum(articles[j]["owned"] for j in fixed) == 115741
            and sum(row["owned"] for row in articles) == 118080, "Wrong sensitivity set")

    def panel(indices, include_arms=False):
        denom = sum(articles[j]["owned"] for j in indices)
        arms = [[sum(vector[j] for j in indices) / denom for vector in pair] for pair in arrays]
        effects = [c-k for k,c in arms]
        avg = sum(effects) / len(effects)
        row = {"owned_targets":denom, "seed_differences_nats":[float(x) for x in effects],
               "mean_difference_nats":float(avg), "geometric_paired_ppl_ratio":math.exp(float(avg))}
        if include_arms:
            row["arms"] = {}
            for i, name in enumerate((KD, CAND)):
                values = [a[i] for a in arms]
                mean = float(sum(values)/len(values))
                row["arms"][name] = {"per_seed_mean_nll":[float(v) for v in values],
                    "per_seed_ppl":[math.exp(float(v)) for v in values], "mean_seed_nll":mean,
                    "ppl_from_mean_seed_nll":math.exp(mean)}
        return row, effects

    primary, effects = panel(all_rows, True)
    result = {"stage":pack["stage"], "master_seed_order":seeds, "primary_28":primary,
              "fixed_26":panel(fixed,True)[0], "article_omissions":{}}
    for name, indices in (("from_28",all_rows),("from_26",fixed)):
        result["article_omissions"][name] = [
            {"omitted":articles[j]["id"], **panel([k for k in indices if k != j])[0]} for j in indices]
    if pack["stage"] == "confirmation":
        require(summarize is not None, "Signed inference implementation required")
        result["registered_confirmation"] = summarize(effects, len(seeds))
    return result


def resource_ledger(packs):
    jobs = {}
    by_digest = {}
    seen_seeds = set()
    seen_inits = set()
    charges = {}
    for pack in packs:
        stage = pack["stage"]
        inits = {p["initialization_sha256"] for p in pack["pairs"]}
        seeds = {p["master_seed"] for p in pack["pairs"]}
        require(not (seen_seeds & seeds or seen_inits & inits), "Cross-stage seed or state reuse")
        seen_seeds.update(seeds)
        seen_inits.update(inits)
        require(pack["jobs"], "Measured physical Job coverage required")
        for entry in pack["jobs"]:
            job_id = entry["allocation_id"]
            h = digest(entry["outer_sha256"])
            wall = number(entry["outer_wall_s"])
            require(isinstance(job_id,str) and job_id.strip() and wall > 0,
                    "Missing unique allocation ID or measured Job time")
            identity = (stage, h, wall)
            require(jobs.get(job_id, identity) == identity and by_digest.get(h,job_id) == job_id,
                    "Physical Job aliases, shared stage or contradictory time")
            jobs[job_id], by_digest[h] = identity, job_id
        arms = [a for p in pack["pairs"] for a in p["arms"].values()]
        charges[stage] = {"completed_arms":len(arms),"applied_updates":127*len(arms),
            "scientific_training_targets":32976*len(arms),"development_targets":118080*len(arms),
            "completed_arm_physical_attempts":sum(a["physical_attempts"] for a in arms),
            "completed_arm_physical_training_target_presentations":
                sum(a["physical_training_target_presentations"] for a in arms)}
    for stage, row in charges.items():
        row["distinct_outer_jobs"] = sum(val[0] == stage for val in jobs.values())
        row["outer_wall_s"] = math.fsum(s for kind,_,s in jobs.values() if kind == stage)
    return {"by_stage":charges, "distinct_outer_jobs":len(jobs),
            "included_outer_wall_s":math.fsum(v[2] for v in jobs.values()),
            "jobs":[{"allocation_id":k,"stage":v[0],"outer_sha256":v[1],"outer_wall_s":v[2]}
                    for k,v in sorted(jobs.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--stage", nargs=3, action="append", required=True,
                        metavar=("STAGE","PACK","SHA256"))
    parser.add_argument("--reviewer-dir", type=Path,
                        default=ROOT / "workstreams/reviewer/language_small_effect")
    args = parser.parse_args()
    roster, articles = public()
    lock = known(args.lock,args.lock_sha256)
    count = validate_lock(lock,roster)
    original_decision(lock)
    names = [stage for stage,_,_ in args.stage]
    require(len(set(names)) == len(names) and all(s in {"pilot","confirmation"} for s in names),
            "Use each eligible stage at most once")
    require(count or "confirmation" not in names, "No confirmation was locked")
    packs, results = [], {}
    for stage,path,expected in args.stage:
        pack = known(path,expected)
        require(pack["lock_sha256"] == args.lock_sha256 and digest(pack["manifest_sha256"]),
                "Compact pack lock or manifest differs")
        validate_pack(pack,stage,roster,articles,count)
        summarize = reviewer_inference(args.reviewer_dir) if stage == "confirmation" else None
        results[stage] = reduce_stage(pack,articles,summarize)
        packs.append(pack)
    print(json.dumps({"lock_sha256":args.lock_sha256, "raw_lock_ref":lock["decision_ref"],
        "input_packs":{s:h for s,_,h in args.stage}, "stages":results, "physical":resource_ledger(packs)},
        sort_keys=True,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
