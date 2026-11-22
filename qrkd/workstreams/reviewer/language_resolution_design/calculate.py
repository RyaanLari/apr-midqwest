"""Small-effect paired-seed power, precision and cost projections. No model or data access."""
import json
import math
from pathlib import Path
from statistics import stdev
import subprocess
import sys
import warnings

import scipy
from scipy.stats import chi2, nct, norm, t
from scipy.integrate import quad

SNAP="ad92041083a86931a930bca69e5bd54ff6a1a100"
INPUTS={
    "paper":SNAP+":workstreams/quantum_extensions/language_minilm_cost/result.json",
    "gpu":"d5ac883bb5c151f65d63c0f1510652158698cc48:workstreams/tensor_networks/language_matched_cost_review/measured.json",
    "warm":SNAP+":workstreams/reviewer/language_warm_suffix/terminal_result.json",
    "m1":SNAP+":workstreams/reviewer/milestone1/gtx_final_inspector.json",
    "wave":SNAP+":state/language_wave.json",
    "teacher":"fcc8fc655d0d5d6f72278d11ef55b3ba245e56a2:handoff/language-minilm-v1/peer/w2-teacher-ref/device/ENDPOINT-RETURN.json",
    "catalogue":SNAP+":state/campaign.json",
    "hs1":SNAP+":research/evidence/language-wave/W2-HS1-R1-PRE.json",
    "ycz":SNAP+":research/evidence/language-wave/W2-YCZ-R1-PRE.json"}
SDS=(.0005,.001,.002,.005)
ALPHA=.05; TARGET=.80

def inputs():
    from hashlib import sha256
    raw={k:subprocess.check_output(["git","show",v]) for k,v in INPUTS.items()}
    return {k:json.loads(v) for k,v in raw.items()}, {k:{"git":INPUTS[k],"sha256":sha256(v).hexdigest()} for k,v in raw.items()}


def operating(n,delta,sigma,power=True):
    df=n-1; nc=math.sqrt(n)*delta/sigma
    c1,c2=t.isf(ALPHA,df),t.isf(ALPHA/2,df)
    h=delta/2
    hplug=c2*sigma/math.sqrt(n)
    # Use positive improvement variable Y = -[candidate NLL - ordinary NLL].
    result={"half_width_if_s_equals_sigma":float(hplug),
            "prob_observed_half_width_le_delta_over_two":float(chi2.cdf(df*(h/hplug)**2,df))}
    if power:
        def right_tail(cut,shift):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    answer=float(nct.sf(cut,df,shift))
                if math.isfinite(answer):
                    return answer
            except RuntimeWarning:
                pass
            # Integrate over the uniform chi-square quantile where the library
            # implementation signals loss of range on an extreme, irrelevant tail.
            def conditional(u):
                return float(norm.sf(cut*math.sqrt(chi2.ppf(u,df)/df)-shift))
            return quad(conditional,0.,1.,epsabs=2e-11,limit=200)[0]
        correct=right_tail(c2,nc)
        result.update(power_two_sided=correct+right_tail(c2,-nc),power_correct_side_95=correct,
                      power_one_sided=right_tail(c1,nc))
    return result


def minimum(delta,sigma,key,limit,greater=True):
    previous=None
    for n in range(2,4001):
        val=operating(n,delta,sigma,power=key.startswith("power_"))[key]
        reached = val>=limit if greater else val<=limit
        if reached:
            return {"n":n,"at_n":val,"at_n_minus_one":previous}
        previous=val
    raise ValueError("unbracketed")


def run():
    j,pins=inputs()
    rows=j["paper"]["primary_table_cells"]
    effects={k:abs(math.log(r["QRKD-Q"]/r["KD"])) for k,r in rows.items()}
    assert all(math.isclose(-v,rows[k]["log_Q_over_KD"],rel_tol=1e-13) for k,v in effects.items())
    arms=j["gpu"]["arms"]; clock=j["gpu"]["processes"]["lu"]
    costs={"cold_selected_update_plus_validation_sum":sum(float(arms[k]["useful_plus_validation"]) for k in ("ordinary_kd","registered_trig_r1")),
           "cold_equal_two_thirds_three_arm_outer":2*float(clock["outer"])/3,
           "warm_actual_two_arm_outer":j["warm"]["elapsed_whole_process_s"],
           "proposed_planning_reserve":150.}
    diffs=[a["trig_minus_kd_nll"] for a in j["m1"]["paired"]]
    ss=stdev(diffs); within=[math.sqrt(ss**2/chi2.ppf(v,1)) for v in (.975,.025)]
    grid=[]
    for k,delta in effects.items():
        for sigma in SDS:
            metrics={"two_sided_power":minimum(delta,sigma,"power_two_sided",TARGET),"directional_power":minimum(delta,sigma,"power_one_sided",TARGET),
                     "plug_in_precision":minimum(delta,sigma,"half_width_if_s_equals_sigma",delta/2,False),
                     "width_assurance_80":minimum(delta,sigma,"prob_observed_half_width_le_delta_over_two",TARGET)}
            n=metrics["two_sided_power"]["n"]
            power_correct=operating(n,delta,sigma)["power_correct_side_95"]
            assert power_correct>=TARGET
            nconf=max(8,n,metrics["width_assurance_80"]["n"])
            grid.append({"reference":k,"delta":delta,"paired_sd":sigma,"counts":metrics,
                         "correct_side_rejection_probability_at_two_sided_n":power_correct,
                         "two_sided_power_only_cost_gpu_hours":{method:n*sec/3600 for method,sec in costs.items()},
                         "combined_confirmation_seeds_if_no_cap":nconf,
                         "additional_pilot_plus_combined_hours_at_150s_per_pair":(8+nconf)*150/3600,
                         "combined_fits_possible_with_72_confirmation_max":nconf<=72})
    # One-sided 90% normal-theory upper confidence bound on between-pair SD from eight development pairs.
    factor=math.sqrt(7/chi2.ppf(.10,7))
    examples=[]
    for observed in SDS:
        upper=float(observed*factor)
        d=effects["S01_arxiv_v1"]
        p=minimum(d,upper,"power_two_sided",TARGET)["n"]
        width=minimum(d,upper,"prob_observed_half_width_le_delta_over_two",TARGET)["n"]
        chosen=max(8,p,width)
        examples.append({"pilot_s":observed,"sigma_upper90":upper,"n_power80":p,"n_width_assurance80":width,
                         "required_confirmation":chosen,"status":"feasible_under_72" if chosen<=72 else "precision_exceeds_cap"})
    thresholds={}
    n=72
    for name,delta in effects.items():
        # At fixed n require P(tcrit*S/sqrt(n)<=h)>=.8. Check the power condition independently.
        sdmax=(delta/2)*math.sqrt(n)/(t.isf(.025,n-1)*math.sqrt(chi2.ppf(.8,n-1)/(n-1)))
        assert operating(n,delta,sdmax)["power_two_sided"]>=.8
        thresholds[name]={"maximum_planning_sd_at_72":float(sdmax),"maximum_pilot_sample_sd_at_72":float(sdmax/factor)}
    return {"scope":"Conditional on independent normal paired seed differences; one fixed model, article panel and prespecified contrast. No new fits, scores, or physical jobs.",
            "documentation":"https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nct.html","scipy":scipy.__version__,"inputs":pins,"reference_cells":rows,
            "time_seconds_per_pair":costs,"three_arm_outer_wall":float(clock["outer"]),"grid":grid,
            "m1_two_seed_gtx_descriptive_only":{"differences":diffs,"sd":ss,"exact_normal_95pc_sd_interval_df1":within},
            "pilot_n":8,"pilot_sd_one_sided_90pc_multiplier":float(factor),"S01_example_pilot_decisions":examples,"planning_cap":thresholds,
            "gpu_budget_snapshot":{"full_wave_cap":14400,"charged":j["wave"]["accounting"]["completed_charge_s"],"reserved":j["wave"]["accounting"]["reserved_s"],
                                  "unreserved_at_snapshot":j["wave"]["accounting"]["unreserved_s"],
                                  "subsequent_teacher_native_outer":j["teacher"]["outer_wall_s"],
                                  "updated_charged":j["teacher"]["updated_wave_gpu_s"],
                                  "remaining_after_teacher":14400-j["teacher"]["updated_wave_gpu_s"]}}

if __name__=="__main__":
    Path(sys.argv[1]).write_bytes((json.dumps(run(),indent=2,allow_nan=False)+"\n").encode())
