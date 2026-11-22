"""Direction-free recovery planning for the fixed 11 paired student seeds."""
import math

KD="ordinary_kd"
CAND="row_l2_sparse_r1"
STEPS=127
FIT=32976
DEV=118080
GATE="e03e937da67cce1c3771a989571d323e17b45c079ebca25d44da1c4f1bbb91af"
LOCK="1ac2946a8ec3ba43d9058ea12b4336663e435e4449eaabe36c3d5ecfd56f8610"
TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"


def check(ok,message):
    if not ok:
        raise ValueError(message)


def journal(trace,charges,witness):
    """Count actual attempts from non-directional fields. Do not inspect objective or article values."""
    step=skips=physical=0
    snapshots=[(0,0,0,0)]
    check(len(trace)<=len(charges)<=len(trace)+1,"Unreconciled first-Job charges")
    for i,row in enumerate(trace):
        check(step<STEPS,"Replay after terminal step")
        expected=witness[step]
        obs=row["observation"]
        charge=charges[i]
        check(row["logical_step"]==charge["logical_step"]==step+1 and
              row["arm_attempt"]==i+1 and charge["global_attempt"]==row["charged_attempt"]
              and row["batch_sha256"]==expected["batch_sha256"]
              and row["reference_relation_sha256"]==expected["relation_sha256"]
              and row["owned_targets"]==charge["expected_owned_targets"]==expected["owned_targets"],
              "Original attempt/tape mismatch")
        physical+=expected["owned_targets"]
        check(obs["adam_step_before"]==step,"Adam cursor mismatch")
        if obs["outcome"]=="applied":
            check(obs["optimizer_step_calls"]==1 and obs["adam_step_after"]==step+1,"Invalid optimizer apply")
            step+=1
        else:
            check(obs["outcome"]=="amp_skip" and obs["optimizer_step_calls"]==0 and obs["adam_step_after"]==step
                  and obs["retry_rng_hashes"] and obs["amp_after"]["scale"]<obs["amp_before"]["scale"],
                  "Invalid verified backoff")
            skips+=1
        snapshots.append((step,skips,i+1,physical))
    if len(charges)>len(trace):
        c=charges[-1]
        check(step<STEPS and c["logical_step"]==step+1 and
              c["expected_owned_targets"]==witness[step]["owned_targets"],"Unknown trailing charge")
    return snapshots


def classify(rows,inventory):
    """Every cell must be explicit. Incomplete scientific stops cannot be reset by a new Job."""
    expected=[(p["master_seed"],arm) for p in rows for arm in p["arm_order"]]
    check(len(rows)==11 and len(set(expected))==len(expected)==22,"Wrong fixed enrollment")
    check(len(inventory)==22,"Census missing a slot")
    started_gap=False
    remaining=[]
    for key, cell in zip(expected,inventory,strict=True):
        check((cell["seed"],cell["arm"])==key,"Seed or arm reordering")
        state=cell["state"]
        check(state in ("sealed","partial_fit","partial_evaluation","untouched"),"Unknown boundary")
        n, s, k=cell["attempts"],cell["skips"],cell["applied"]
        check(all(type(v) is int and v>=0 for v in (n,s,k)) and k<=STEPS and n<=130,
              "Invalid original physical or scientific counters")
        check(s<4 and n==k+s,"Scientific skip stop or unresolved precharge; cannot automatically continue")
        check(not started_gap or state=="untouched","Work after first incomplete cell")
        check(type(cell["evaluated_targets"]) is int and 0<=cell["evaluated_targets"]<=DEV,
              "Invalid article debit")
        if state=="sealed":
            check(k==STEPS and cell["evaluated_targets"]==DEV,"Sealed arm dose missing")
        else:
            started_gap=True
            if state=="untouched":
                check(n==0 and cell["evaluated_targets"]==0 and cell.get("checkpoint") is None,"Touched cell")
            else:
                cp=cell["checkpoint"]
                check(cp is not None and cp["applied"]==k and cp["attempts"]==n and cp["skips"]==s,
                      "Durable state differs from last observed update; tail replay needs a separately verified route")
                if state=="partial_fit":
                    check(k<STEPS and cell["evaluated_targets"]==0,"Evaluation before training terminal")
                else:
                    check(k==STEPS,"Incomplete scientific dose")
            remaining.append(cell)
    check(remaining,"Original cohort complete; recovery inapplicable")
    return remaining


def forecast(remaining, observation):
    """Observed cell clock projection using full fitting and scoring costs; preserve forecast vs bound."""
    fit, score, setup = (observation[k] for k in ("fit_s_per_arm","score_s_per_arm","setup_s_per_arm"))
    check(all(math.isfinite(v) and v>=0 for v in (fit,score,setup)), "Invalid measured clocks")
    native=math.fsum(fit*(STEPS-c["applied"])/STEPS + score*(DEV-c["evaluated_targets"])/DEV + setup
                     for c in remaining)
    return {"missing_arms":len(remaining),"missing_updates":sum(STEPS-c["applied"] for c in remaining),
            "missing_evaluation_targets":sum(DEV-c["evaluated_targets"] for c in remaining),
            "projected_native_s":native,"proposed_600s_remainder_s":600-native,
            "includes_uncertain_startup_and_drain":False}
