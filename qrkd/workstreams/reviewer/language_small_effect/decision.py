"""Score-blind confirmation-size rule. Inputs expose a sample SD and public wall seconds only."""
import argparse
import json
import math
from pathlib import Path
from scipy.optimize import brentq
from scipy.stats import chi2, nct, t

M = -math.log(1.9547/1.9573)
M2 = -math.log(1.9515/1.9573)
UPPER_FACTOR = math.sqrt(7/chi2.ppf(.10,7))
PILOT_LIMIT = 1200.
CONFIRM_LIMIT = 10800.
WAVE_LIMIT = 14400.
RESERVE_PER_PAIR = 150.


def board():
    result=[]
    for n in range(8,73):
        df=n-1
        critical=t.ppf(.975,df)
        def power(nc):
            return nct.sf(critical,df,nc)+nct.cdf(-critical,df,nc)
        critical_nc=brentq(lambda nc:power(nc)-.8,0.,12.,xtol=1e-12)
        power_ceiling=M*math.sqrt(n)/critical_nc
        width_ceiling=M*math.sqrt(n)/(2*critical*math.sqrt(chi2.ppf(.8,df)/df))
        result.append({"n":n,"critical_t":float(critical),"critical_noncentrality":float(critical_nc),
                       "sigma_ceiling_two_sided_power":float(power_ceiling),"sigma_ceiling_width_assurance":float(width_ceiling),
                       "pilot_s_ceiling":float(min(power_ceiling,width_ceiling)/UPPER_FACTOR)})
    assert all(b["pilot_s_ceiling"]>a["pilot_s_ceiling"] for a,b in zip(result,result[1:]))
    return result


def decide(s, pilot_wall_s, remaining_uncommitted_wave_s, thresholds=None):
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in (s,pilot_wall_s,remaining_uncommitted_wave_s)):
        raise ValueError("Expected finite, nonnegative sample SD and wall counters")
    if pilot_wall_s<=0 or remaining_uncommitted_wave_s>WAVE_LIMIT:
        raise ValueError("A measured completed pilot and valid remaining resource meter are required")
    thresholds=board() if thresholds is None else thresholds
    n=next((row["n"] for row in thresholds if s<=row["pilot_s_ceiling"]),None)
    per_pair=max(RESERVE_PER_PAIR,pilot_wall_s/8)
    available=min(CONFIRM_LIMIT, remaining_uncommitted_wave_s)
    reserve=None if n is None else n*per_pair
    if pilot_wall_s>PILOT_LIMIT: status="no_confirmation_pilot_exceeded_physical_cap"
    elif n is None:status="no_confirmation_required_n_exceeds_72"
    elif reserve>available:status="no_confirmation_required_wall_exceeds_available"
    else:status="variance_and_wall_eligible_pending_signed_confirmation_release"
    return {"primary_magnitude":M,"pilot_sample_sd_nats":s,"upper_sd90":s*UPPER_FACTOR,"n_required_within_cap":n,
            "confirmation_n":n if status.startswith("variance_and_wall_eligible") else 0,"status":status,
            "all_pilot_gpu_wall_s":pilot_wall_s,"remaining_uncommitted_wave_s":remaining_uncommitted_wave_s,
            "reserved_s_per_confirmatory_pair":per_pair,"required_confirmation_wall_s":reserve,"available_confirmation_wall_s":available,
            "empirical_zero_sd":s==0}


def selftest():
    b=board()
    assert [row["n"] for row in b]==list(range(8,73))
    assert all(r["sigma_ceiling_width_assurance"]<r["sigma_ceiling_two_sided_power"] for r in b)
    cases={0.:8,.0005:10,.001:29,.002:0,.005:0}
    for s,n in cases.items(): assert decide(s,1000.,12000.,b)["confirmation_n"]==n
    for row in b:
        x=row["pilot_s_ceiling"];k=row["n"]
        assert decide(x,1200.,10800.,b)["confirmation_n"]==k
        assert decide(math.nextafter(x,0.),1200.,10800.,b)["confirmation_n"]==k
        assert decide(math.nextafter(x,math.inf),1200.,10800.,b)["confirmation_n"]==(k+1 if k<72 else 0)
    assert decide(.001,1200.,4350.,b)["confirmation_n"]==29
    assert decide(.001,1200.,math.nextafter(4350.,0.),b)["confirmation_n"]==0
    assert decide(.001,math.nextafter(1200.,math.inf),10800.,b)["confirmation_n"]==0
    for s in (-1.,float("nan"),float("inf")):
        try:decide(s,1000.,12000.,b)
        except ValueError:pass
        else:raise AssertionError("invalid SD accepted")
    return {"primary_magnitude":M,"secondary_context":M2,"pilot_sd_upper_factor":UPPER_FACTOR,
            "inclusive_boundaries_tested":len(b),"no_new_model_or_score_access":True,
            "boundary_rule":"Use the unrounded sample SD as released and the serialized binary64 inclusive thresholds; no rounded SD, mean or efficacy comparison enters the count.",
            "limits":{"pilot_s":PILOT_LIMIT,"confirmation_s":CONFIRM_LIMIT,"standing_s":WAVE_LIMIT},"thresholds":b}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--selftest",type=Path)
    ap.add_argument("--sample-sd",type=float);ap.add_argument("--pilot-wall",type=float);ap.add_argument("--remaining-wave-wall",type=float)
    args=ap.parse_args()
    if args.selftest:
        if any(val is not None for val in (args.sample_sd,args.pilot_wall,args.remaining_wave_wall)):ap.error("Fixture mode cannot accept a real SD")
        args.selftest.write_bytes((json.dumps(selftest(),indent=2,allow_nan=False)+"\n").encode())
    elif any(val is None for val in (args.sample_sd,args.pilot_wall,args.remaining_wave_wall)):ap.error("Expected SD and both clock totals")
    else:print(json.dumps(decide(args.sample_sd,args.pilot_wall,args.remaining_wave_wall),indent=2,allow_nan=False))
