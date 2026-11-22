"""Cross-check the conditional native launch boundary against every feasible masked size using synthetic data."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

from masked_decision import FIXED, check
from reconcile_lock import component_limits, reconcile

REF = "c642444480a1a9d91e443ce97937940cea1f59b7"
DIR = "workstreams/experiments/language_small_effect/"
REVIEWER = "01a20188-c71a-7c51-9938-ddccdca93cd0"


def blob(ref,path):
    return subprocess.check_output(["git","show",ref+":"+path])


def load(name):
    raw=blob(REF,DIR+name+".py")
    m=types.ModuleType(name)
    m.__file__=str(Path(__file__).with_name(name+".py"))
    sys.modules[name]=m
    exec(compile(raw,m.__file__,"exec"),m.__dict__)
    return m,hashlib.sha256(raw).hexdigest()


def reject(fn):
    try:
        fn()
    except ValueError:
        return 1
    raise AssertionError("The native confirmation accepted an invalid lock")


def main():
    hashes={}
    for name in ("contract","fit","run_pilot","run_confirmation"):
        mod,hashes[name+".py"]=load(name)
    roster=json.loads(blob("139f918c2803b6510c646f822b76e91fe64e1165",
                           "workstreams/tensor_networks/language_small_effect_roster/roster.json"))
    ordered=mod.checked_roster(roster)
    thresholds,_=component_limits()
    shared=("status","empirical_zero_sd","n_required_within_cap","confirmation_n","reserved_s_per_confirmatory_pair",
            "required_confirmation_wall_s","available_confirmation_wall_s")
    prior,wall,other=737.7542274000589,930.,25.
    remaining=14400-prior-wall-other
    rejected=0
    earlier=0.
    for cut in thresholds:
        s=(cut["pilot_s_ceiling"]+earlier)/2
        earlier=cut["pilot_s_ceiling"]
        r=reconcile(s,wall,remaining)
        n=r["confirmation_n"]
        assert n==cut["n"]
        blind={**FIXED,**{k:r[k] for k in shared},"sample_sd_nats":s,"sigma_upper90_nats":r["upper_sd90"],
               "escrow_sha256":"a"*64,"all_pilot_gpu_wall_s":wall,"remaining_uncommitted_wave_s":remaining}
        blind_sha=hashlib.sha256(json.dumps(blind,sort_keys=True).encode()).hexdigest()
        independent={"execution_id":"W2-SMALL-R1-P8","stage":"masked_variance_decision","reviewer_id":REVIEWER,
                     "pilot_blind_receipt_sha256":blind_sha,**check(blind,prior,wall,other)}
        signed=hashlib.sha256(json.dumps(independent,sort_keys=True).encode()).hexdigest()
        lock={"masked_receiver_source_sha256":FIXED["source_sha256"],"execution_id":mod.ID,"status":"locked_feasible","pilot_n":8,"primary_magnitude":mod.PRIMARY,
              "roster_sha256":FIXED["roster_sha256"],"fixed_before_outcome_unblinding":True,"no_pilot_scores_accessed":True,
              "pilot_blind_receipt_sha256":blind_sha,"independent_sd_cost_review_sha256":signed,"n":n,
              "ordered_confirmation_seed_ids":[x["master_seed"] for x in ordered[:n]],
              "pilot_outer_gpu_s":wall,"wave_used_gpu_s":prior+wall,"other_live_reservations_s":other,
              "reserved_outer_gpu_s":r["required_confirmation_wall_s"],"pilot_sd_upper90":r["upper_sd90"],
              "required_power_n":r["power_required_n_2_to_72"],"required_precision_n":r["precision_required_n_2_to_72"]}
        actual,limits=mod.validate_lock(lock,ordered,blind_sha,signed)
        mod.validate_upstream(lock,blind,independent)
        assert actual==ordered[:n] and limits["max_evaluation_targets"]==2*n*118080
        assert limits["max_utility_updates"]==2*n*131 and limits["max_utility_wall_s"]==150*n
        for patch in ({"source_sha256":"6cf6853540582f4736db7848324bb4fdd8c5376a1e36666ed6d052a8e4970122"},{"confirmation_n":0},{"n_required_within_cap":n+1},{"status":"no_confirmation_required_n_exceeds_72"},
                      {"per_seed":[]},{"sigma_upper90_nats":0.},{"required_confirmation_wall_s":150*n+1}):
            rejected+=reject(lambda:mod.validate_upstream(lock,{**blind,**patch},independent))
        for patch in ({"precision_required_n_2_to_72":n+1},{"power_required_n_2_to_72":1},
                      {"pilot_blind_receipt_sha256":"0"*64},{"remaining_uncommitted_wave_s":remaining+1},
                      {"status":"no_confirmation_pilot_exceeded_physical_cap"}):
            rejected+=reject(lambda:mod.validate_upstream(lock,blind,{**independent,**patch}))
        for patch in ({"masked_receiver_source_sha256":"6cf6853540582f4736db7848324bb4fdd8c5376a1e36666ed6d052a8e4970122"},{"n":n-1},{"ordered_confirmation_seed_ids":list(reversed(lock["ordered_confirmation_seed_ids"]))},
                      {"wave_used_gpu_s":prior},{"other_live_reservations_s":14400}):
            rejected+=reject(lambda:mod.validate_lock({**lock,**patch},ordered,blind_sha,signed))
    return {"source_git":REF,"source_sha256":hashes,"all_feasible_locked_counts_replayed":len(thresholds),
            "altered_inputs_rejected":rejected,"kernel_or_student_calls":0,"accessed_new_outcome_values":False}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
