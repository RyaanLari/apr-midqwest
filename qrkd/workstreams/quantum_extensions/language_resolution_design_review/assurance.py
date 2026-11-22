"""Compare the committed proposal with independent integration, counting and physical clocks."""
import hashlib
import json
import math
import subprocess
from pathlib import Path
from scipy.special import gammainc, gammaincinv
from check import critical, tails, reach, EFFECT, SD

BASE=Path(__file__).resolve().parent
REF="76e3505e1f4c8955df19d366632835923cdde2f3:workstreams/reviewer/language_resolution_design/design.json"


def probability(n,sd,delta):
    # Pr[S/sigma <= delta*sqrt(n)/(2*tcrit*sigma)] for any finite n>=2.
    x=delta*math.sqrt(n)/(2*critical(n)*sd)
    return float(gammainc((n-1)/2, (n-1)*x*x/2))


def main():
    raw=subprocess.check_output(["git","show",REF],cwd=BASE.parents[2])
    proposal=json.loads(raw)
    own=json.loads((BASE/"grid.json").read_bytes())
    clocks=json.loads((BASE/"cost.json").read_bytes())["paired_clock_s"]
    peer=proposal["time_seconds_per_pair"]
    assert list(clocks.values())==[peer[z] for z in ("cold_selected_update_plus_validation_sum","cold_equal_two_thirds_three_arm_outer","warm_actual_two_arm_outer")]
    assurance=[]
    maxp=0.
    for row in own["values"]:
        delta,sd=row["effect"],row["sd"]
        n=reach(lambda n: probability(n,sd,delta)>=.80)
        assurance.append({"effect":delta,"sd":sd,"n":n,"probability":probability(n,sd,delta),"previous_probability":probability(n-1,sd,delta) if n>2 else None})
        if delta==.02:
            continue
        match,=[r for r in proposal["grid"] if math.isclose(r["delta"],delta,rel_tol=1e-12) and r["paired_sd"]==sd]
        for key,ind in (("two_sided_power","n_power"),("directional_power","n_one_sided"),("plug_in_precision","n_width")):
            assert match["counts"][key]["n"]==row[ind]
        assert n==match["counts"]["width_assurance_80"]["n"]
        q=match["counts"]
        for a,b in ((row["power_at_n"],q["two_sided_power"]["at_n"]),
                    (row["one_tail_power"],q["directional_power"]["at_n"]),
                    (probability(n,sd,delta),q["width_assurance_80"]["at_n"])):
            maxp=max(maxp,abs(a-b))
        nconf=max(8,n,row["n_power"])
        assert nconf==match["combined_confirmation_seeds_if_no_cap"]
        assert (nconf<=72)==match["combined_fits_possible_with_72_confirmation_max"]
        assert (8+nconf)*150/3600==match["additional_pilot_plus_combined_hours_at_150s_per_pair"]
    assert maxp<3e-9
    factor=math.sqrt(7/(2*gammaincinv(3.5,.1)))
    assert math.isclose(factor,proposal["pilot_sd_one_sided_90pc_multiplier"],rel_tol=1e-13)
    caps={}
    for key,c in proposal["planning_cap"].items():
        e=EFFECT[0 if key.startswith("S01") else 1]
        sd=c["maximum_planning_sd_at_72"]
        assert abs(probability(72,sd,e)-.8)<2e-10 and sum(tails(72,e,sd))>=.8
        assert abs(sd/factor-c["maximum_pilot_sample_sd_at_72"])<1e-13
        caps[key]=sd/factor
    for pr in proposal["S01_example_pilot_decisions"]:
        sd=pr["pilot_s"]*factor
        assert abs(pr["sigma_upper90"]-sd)<1e-13
        n=reach(lambda n:probability(n,sd,EFFECT[0])>=.8)
        p=pr["n_power80"]
        assert sum(tails(p,EFFECT[0],sd))>=.8 and sum(tails(p-1,EFFECT[0],sd))<.8
        assert n==pr["n_width_assurance80"] and max(8,n,p)==pr["required_confirmation"]
    return {"peer_source":REF,"peer_sha256":hashlib.sha256(raw).hexdigest(),"all_32_common_counts_match":True,
            "max_selected_probability_disagreement":maxp,"width_assurance":assurance,"pilot_sigma_upper_factor_8_pairs":factor,
            "maximum_observed_pilot_sd_at_72":caps,"all_clock_checks_and_pilot_stopping_examples_pass":True,
            "maximum_projected_8_plus_72_pair_reserve_seconds":80*150}


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
