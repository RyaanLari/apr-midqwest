"""Reduce C's 22 immutable native fitting journals without reading any endpoint."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
import struct
import time

PROTOCOL = "da492c698a03ce0fc48d54ad793b6669320c9594"
AUTHORITY_SHA = "dfc1b893bb1ec60c6defc4a57cbc04fb08c4d6fa3c23a2983185b239ebc5a45f"
KD, R1 = "ordinary_kd", "row_l2_sparse_r1"
DOSE = 127
WINDOWS = {"all": (1,127,32976), "early": (1,42,10955),
           "middle": (43,85,11124), "late": (86,127,10897)}
T10 = 2.2281388519649385
OUTCOMES = ("ce", "temperature_squared_teacher_kl", "native_total_objective")
FIXED_TRACE = "fit-attempts.jsonl"
ATTEMPT_AUDIT_SCHEMA = (
    "logical_step", "arm_attempt", "charged_attempt", "physical_job", "native_physical_segment",
    "owned_targets", "batch_sha256", "reference_relation_sha256", "pair_occurrences",
    "outcome", "optimizer_step_calls", "adam_step_before", "adam_step_after", "amp_found_inf",
    "grad_scale_before", "grad_scale_after", "candidate_raw_huber",
)


def need(ok, context):
    if not ok:
        raise ValueError(context)


def sha(raw):
    return sha256(raw).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",",":"), ensure_ascii=False,
                          allow_nan=False).encode("utf8"))


def is_sha(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def read_hashed(path, expected):
    raw = path.read_bytes()
    need(sha(raw) == expected, f"Digest mismatch for {path.name}")
    return raw


def trace_path(root, seed, arm):
    return root / "escrow" / f"seed-{seed}" / arm / FIXED_TRACE


@dataclass(frozen=True)
class Fit:
    step: int
    owned: int
    ce: float | None
    kd: float | None
    objective: float
    pairs: int

    def packed_record(self):
        return [self.ce,self.kd,self.objective,self.owned]


def amp_apply(row, previous_after, step, label):
    values, obs = row["values"], row["observation"]
    before, after = obs["amp_before"], obs["amp_after"]
    start, end = before["scale"], after["scale"]
    inf = obs["amp_found_inf"]
    need((previous_after is None or previous_after == before) and
         finite(start) and finite(end) and min(start,end) > 0 and
         start == values["scale_before"] and end == values["scale_after"] and
         obs["adam_step_before"] == step-1 and bool(inf) and
         all(isinstance(device,str) and finite(v) and v >= 0 for device,v in inf),
         "Unreconciled scaler/cursor " + label)
    if obs["outcome"] == "applied":
        need(values["optimizer_applied"] is True and obs["optimizer_step_calls"] == 1 and
             obs["adam_step_after"] == step and end >= start and all(v == 0 for _,v in inf) and
             obs["retry_rng_hashes"] is None, "Unverified optimizer application " + label)
        return True, after
    rng = obs["retry_rng_hashes"]
    need(obs["outcome"] == "amp_skip" and values["optimizer_applied"] is False and
         obs["optimizer_step_calls"] == 0 and obs["adam_step_after"] == step-1 and
         end == start * before["backoff_factor"] < start and any(v>0 for _,v in inf) and
         isinstance(rng,dict) and set(rng) == {"cpu","cuda"} and all(is_sha(v) for v in rng.values()),
         "Unverified skip " + label)
    return False, after


def values_on_attempt(row, cell, source, label):
    values = row["values"]
    ce, kd, obj = values.get("task_ce_sum"), values.get("kd_sum"), values["objective"]
    need(finite(obj) and all(v is None or finite(v) for v in (ce,kd)), "Invalid fitting value " + label)
    n = source["owned_targets"]
    need(n == row["owned_targets"] == values["valid_targets"] and row["batch_sha256"] == source["batch_sha256"]
         and row["reference_relation_sha256"] == source["relation_sha256"], "Registered B4 differs " + label)
    need(row["pair_occurrences"] == (source["pair_occurrences"] if cell["arm"] == R1 else 0),
         "Attempt occurrence count differs " + label)
    relation = values["relation"]
    raw = 0.
    if cell["arm"] == R1:
        plan = {k: relation[k] for k in ("keys","pairs","triples")}
        need(digest(plan) == source["relation_sha256"] and len(plan["pairs"]) == row["pair_occurrences"]
             and set(relation["raw_losses"]) == ({"relation"} if plan["pairs"] else set()),
             "Native relation receipt differs " + label)
        raw = relation["raw_losses"].get("relation",0.)
        need(finite(raw) and raw >= 0, "Invalid native Huber " + label)
    else:
        need(relation is None, "Ordinary KD executed a relation " + label)
    residual = None
    if ce is not None and kd is not None:
        residual = abs((.5*ce+.5*kd)/n + cell["coefficient"]*raw - obj)
        need(residual <= 3e-6, "Native objective reconstruction differs " + label)
    return Fit(source["step"], n, ce, kd, obj, row["pair_occurrences"]), residual


def read_cell(cell, original, recovery, witness, prefix, original_prefix, charge):
    seed, arm = (cell[k] for k in ("seed","arm"))
    is_recovery = cell["stage"] == "recovery"
    need(is_recovery or cell["stage"] == "first_job", "Unknown physical stage")
    root = recovery if is_recovery else original
    raw = read_hashed(trace_path(root,seed,arm), cell["fit_attempts_sha256"])
    lines = raw.splitlines(keepends=True)
    need(bool(lines) and all(line.endswith(b"\n") for line in lines), "Invalid native JSONL framing")
    contains_prefix = (seed, arm) == (prefix["seed"],prefix["arm"])
    keep = prefix["lines"] if contains_prefix else 0
    if contains_prefix:
        need(is_recovery and b"".join(lines[:keep]) == original_prefix and len(original_prefix) == prefix["bytes"],
             "Original 31-update KD prefix was replaced or re-encoded")
    applied, attempts, residual, audit = [],[],[],[]
    previous_after = None
    for i,line in enumerate(lines,1):
        row = json.loads(line)
        step = len(applied) + 1
        label = f"{seed}/{arm} logical {step} attempt {i}"
        phase = "first_job" if not is_recovery or i <= keep else "recovery"
        need(step <= DOSE and row["logical_step"] == step and row["arm_attempt"] == i and
             row["charged_attempt"] == charge[phase] + 1, "Unmatched Job precharge " + label)
        tags = "recovery" if contains_prefix and i > keep else None
        need(row.get("physical_segment") == tags, "Unexpected physical trace segment tag " + label)
        charge[phase] += 1
        fit, err = values_on_attempt(row,cell,witness[step-1],label)
        apply, previous_after = amp_apply(row,previous_after,step,label)
        attempts.append((fit.step,fit.owned,apply,phase))
        values, obs = row["values"], row["observation"]
        raw_loss = values["relation"]["raw_losses"].get("relation") if arm == R1 else None
        audit.append([step, i, row["charged_attempt"], phase, tags, fit.owned, row["batch_sha256"],
                      row["reference_relation_sha256"], fit.pairs, obs["outcome"], obs["optimizer_step_calls"],
                      obs["adam_step_before"], obs["adam_step_after"], obs["amp_found_inf"],
                      values["scale_before"], values["scale_after"], raw_loss])
        if err is not None:
            residual.append(err)
        if apply:
            applied.append(fit)
    need(len(applied)==cell["scientific_updates"]==DOSE and len(attempts)==cell["physical_attempts"] and
         len(attempts)-len(applied)==cell["verified_amp_skips"] and
         sum(r[1] for r in attempts)==cell["physical_training_target_presentations"] and
         sum(r.owned for r in applied)==cell["owned_training_targets"] and
         sum(r.pairs for r in applied)==cell["relation_occurrences"], "Fitting trace dose differs from its seal")
    if contains_prefix:
        need(sum(r[1] for r in attempts[:keep] if r[2])==prefix["owned"] and
             all(r[2] for r in attempts[:keep]), "Original KD prefix owner count differs")
    return applied, attempts, audit, {
        "native_trace_sha256": sha(raw), "native_trace_bytes": len(raw),
        "complete_receipt_sha256": cell["complete_sha256"],
        "applied_numerator_sha256": digest([r.packed_record() for r in applied]),
        "attempt_audit_sha256": digest(audit),
        "max_native_objective_reconstruction_abs": max(residual,default=None),
        "native_objective_reconstruction_tested_attempts": len(residual),
    }


def block(applied, attempts, lo, hi, target_count):
    rows = [r for r in applied if lo <= r.step <= hi]
    phys = [r for r in attempts if lo <= r[0] <= hi]
    owns = sum(r.owned for r in rows)
    need(owns == target_count and [r.step for r in rows] == list(range(lo,hi+1)), "Invalid fixed window dose")
    ce = math.fsum(r.ce for r in rows) if all(r.ce is not None for r in rows) else None
    kd = math.fsum(r.kd for r in rows) if all(r.kd is not None for r in rows) else None
    obj = math.fsum(r.objective for r in rows)
    return {
        "owned_targets": owns, "applied_updates": len(rows), "precharged_attempts": len(phys),
        "physical_target_presentations": sum(r[1] for r in phys),
        "verified_amp_skips": sum(not r[2] for r in phys),
        "ordered_relation_occurrences": sum(r.pairs for r in rows),
        "ce_sum": ce, "temperature_squared_teacher_kl_sum": kd,
        "native_logged_objective_step_sum": obj,
        "ce_per_owned": ce / owns if ce is not None else None,
        "temperature_squared_teacher_kl_per_owned": kd / owns if kd is not None else None,
        "equal_applied_update_mean_native_objective": obj / len(rows),
    }


def delta(left,right,k,denominator):
    x,y = left[k],right[k]
    return (x-y)/denominator if x is not None and y is not None else None


def ci(values):
    n = len(values)
    if n != 11 or any(v is None for v in values):
        return {"status":"incomplete_required_component", "available_seeds":sum(v is not None for v in values)}
    center, sd = mean(values), stdev(values)
    se = sd / math.sqrt(n)
    return {"n":n, "mean":center, "sd":sd, "se":se,
            "pointwise_95_interval":[center-T10*se,center+T10*se],
            "min":min(values), "max":max(values), "negative":sum(v < 0 for v in values),
            "exact_zero":sum(v == 0 for v in values), "positive":sum(v > 0 for v in values)}


def equality(candidate, reference):
    pairs = [(candidate.ce,reference.ce),(candidate.kd,reference.kd)]
    return [{"R1":x,"KD":y, "delta":x-y if x is not None and y is not None else None,
             "exact_binary64":struct.pack(">d",x)==struct.pack(">d",y) if x is not None and y is not None else None}
            for x,y in pairs]


def reduce(auth, witness, original, recovery):
    need(len(witness["steps"]) == DOSE and witness["native_tape_sha256"] == auth["fit_tape_sha256"],
         "Unexpected registered fitting witness")
    prefix = auth["original_prefix"]
    original_prefix = read_hashed(trace_path(original,prefix["seed"],prefix["arm"]),prefix["sha256"])
    need(len(original_prefix.splitlines())==prefix["lines"] and len(original_prefix)==prefix["bytes"],
         "Original partial trace is not the retained 31-line prefix")
    charge = {"first_job":0,"recovery":0}
    grouped, packed = {},[]
    for cell in auth["cells"]:
        applied, attempts, audit, evidence = read_cell(cell,original,recovery,witness["steps"],prefix,original_prefix,charge)
        data = {
            "first":applied[0], "evidence":evidence,
            "windows":{k:block(applied,attempts,*scope) for k,scope in WINDOWS.items()},
        }
        grouped.setdefault(cell["seed"],{})[cell["arm"]] = data
        packed.append({"seed":cell["seed"],"arm":cell["arm"],"native_trace_sha256":evidence["native_trace_sha256"],
                       "applied_numerator_sha256":evidence["applied_numerator_sha256"],
                       "records":[r.packed_record() for r in applied],
                       "attempt_audit_sha256":evidence["attempt_audit_sha256"],"attempt_audit":audit})
    need(list(grouped)==auth["seed_order"] and set(charge)=={"first_job","recovery"} and
         charge["first_job"]==auth["original_job_attempts"] and charge["recovery"]==auth["recovery_job_new_attempts"],
         "Cohort or physical Job counter differs")
    seeds = []
    for seed,arms in grouped.items():
        cells = [c for c in auth["cells"] if c["seed"]==seed]
        need(set(arms)=={R1,KD} and len({c["initialization_sha256"] for c in cells})==1 and
             len({c["initial_state_sha256"] for c in cells})==1 and len({c["teacher_sha256"] for c in cells})==1,
             "Paired state, teacher or arm differs")
        cd, kd = arms[R1],arms[KD]
        first_ce, first_kl = equality(cd["first"],kd["first"])
        contrasts = {}
        for label in WINDOWS:
            c,k = cd["windows"][label],kd["windows"][label]
            contrasts[label] = {
                "ce":delta(c,k,"ce_sum",c["owned_targets"]),
                "temperature_squared_teacher_kl":delta(c,k,"temperature_squared_teacher_kl_sum",c["owned_targets"]),
                "native_total_objective":delta(c,k,"native_logged_objective_step_sum",c["applied_updates"]),
            }
        contrasts["late_minus_early"] = {
            name:delta(contrasts["late"],contrasts["early"],name,1) for name in OUTCOMES
        }
        seeds.append({"seed":seed,"cold_initialization_sha256":cells[0]["initialization_sha256"],
                      "cold_restore_sha256":cells[0]["initial_state_sha256"],"teacher_sha256":cells[0]["teacher_sha256"],
                      "first_update_pre_update_native_ce_sum":first_ce,
                      "first_update_pre_update_native_temperature_squared_teacher_kl_sum":first_kl,
                      "R1_minus_KD":contrasts,
                      "by_arm":{arm:{k:v for k,v in d.items() if k!="first"} for arm,d in arms.items()}})
    fit_dose = [d["windows"]["all"] for s in seeds for d in s["by_arm"].values()]
    complete_updates = sum(d["applied_updates"] for d in fit_dose)
    complete_owned = sum(d["owned_targets"] for d in fit_dose)
    need(complete_updates == auth["scientific_updates"] and complete_owned == auth["owned_fitting_targets"],
         "Complete scientific C dose reconciles incorrectly")
    intervals = {label:{name:ci([r["R1_minus_KD"][label][name] for r in seeds]) for name in OUTCOMES}
                 for label in (*WINDOWS,"late_minus_early")}
    result = {
        "study":"W2-SMALL-R1-C-FITPATH","protocol":PROTOCOL,
        "units":{"ce":"native recorded gold CE numerator / owned fitting targets",
                 "temperature_squared_teacher_kl":"native recorded T² KL(teacher||student) numerator / owned fitting targets",
                 "native_total_objective":"equal-applied-update arithmetic mean of native total objective; includes treatment auxiliary"},
        "temperature":2., "kd_beta":.5, "relation_coefficient":.025,
        "paired_seeds":len(seeds), "applied_updates":complete_updates, "owned_fitting_targets":complete_owned,
        "cohort_physical_target_presentations":sum(d["physical_target_presentations"] for d in fit_dose),
        "verified_amp_skips":sum(d["verified_amp_skips"] for d in fit_dose),
        "physical_precharges":charge, "original_preserved_prefix":prefix,
        "seed_paired_descriptive_pointwise_intervals":intervals,
        "first_update_match_counts":{
            "ce":sum(r["first_update_pre_update_native_ce_sum"]["exact_binary64"] is True for r in seeds),
            "temperature_squared_teacher_kl":sum(r["first_update_pre_update_native_temperature_squared_teacher_kl_sum"]["exact_binary64"] is True
                                                      for r in seeds),
        },
        "ordinary_absolute_seed_summaries": {
            label:{k:ci([r["by_arm"][KD]["windows"][label][k] for r in seeds])
                   for k in ("ce_per_owned","temperature_squared_teacher_kl_per_owned")}
            for label in WINDOWS
        },
        "by_seed":seeds,
        "protected_or_development_scores_read":0,
    }
    return result, packed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-job",type=Path,required=True)
    p.add_argument("--recovery-job",type=Path,required=True)
    p.add_argument("--authority",type=Path,required=True)
    p.add_argument("--witness",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--numerators-gzip",type=Path,help="Authorized compact fit-only transport")
    args = p.parse_args()
    wall,cpu = time.perf_counter(),time.process_time()
    for destination in (args.output,args.numerators_gzip):
        if destination:
            need(not destination.exists() and not any(destination.resolve().is_relative_to(x.resolve())
                    for x in (args.original_job,args.recovery_job)),
                 "Use a fresh destination outside both native Jobs")
    need(args.original_job.resolve()!=args.recovery_job.resolve(), "Both physical jobs require distinct roots")
    authority = json.loads(read_hashed(args.authority,AUTHORITY_SHA))
    witness = json.loads(read_hashed(args.witness,authority["witness_sha256"]))
    result, numerators = reduce(authority,witness,args.original_job,args.recovery_job)
    result["input"] = {"authority_sha256":AUTHORITY_SHA,"witness_sha256":authority["witness_sha256"],
                       "reducer_sha256":sha(Path(__file__).read_bytes())}
    if args.numerators_gzip:
        payload = json.dumps({"study":result["study"],"schema":[
            "task_ce_sum","kd_sum_already_T_squared","native_logged_objective","owned_targets"],
            "ordering":"applied logical updates 1-127 per listed signed arm",
            "attempt_audit_schema":ATTEMPT_AUDIT_SCHEMA,
            "attempt_audit_ordering":"physical attempts in per-arm journal order; charged attempt is Job-local",
            "arms":numerators},
            allow_nan=False,separators=(",",":")).encode("utf8")
        blob = gzip.compress(payload,mtime=0)
        with args.numerators_gzip.open("xb") as f:
            f.write(blob)
        result["optional_numerator_sha256"] = {"json":sha(payload),"gzip":sha(blob),"gzip_bytes":len(blob)}
    result["reducer_process_seconds"] = {"wall":time.perf_counter()-wall,"cpu":time.process_time()-cpu}
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("Complete signed C fitting-only summaries written.")


if __name__=="__main__":
    main()
