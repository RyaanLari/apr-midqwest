"""Confirmation-only confidence decisions; this module never opens pilot paths."""
from fractions import Fraction
import math
from statistics import mean
from scipy.stats import t
from decision import M,M2

def assess_interval(low,high,benchmark):
    tol=64*math.ulp(max(abs(low),abs(high),benchmark,M))
    border=-benchmark
    if high==border or high<border-tol:
        return "supports_benefit_at_least_benchmark"
    if low>border+tol:
        return "excludes_benefit_at_least_benchmark"
    return "inconclusive_at_benchmark"

def summarize(differences,expected_n):
    if len(differences)!=expected_n or not 8<=expected_n<=72:
        raise ValueError("Incomplete or nonregistered confirmation sample")
    data=[x if isinstance(x,Fraction) else Fraction.from_float(float(x)) for x in differences]
    n=len(data);center=sum(data)/n
    var=sum((x-center)**2 for x in data)/(n-1)
    avg=float(center); s=math.sqrt(float(var));se=s/math.sqrt(n);critical=t.isf(.025,n-1)
    half=critical*se;lower=avg-half;upper=avg+half
    tol=64*math.ulp(max(abs(lower),abs(upper),M))
    tiny=upper < -tol
    endpoints={"original_M":assess_interval(lower,upper,M),"revision_context":assess_interval(lower,upper,M2),
               "existing_002":assess_interval(lower,upper,.02)}
    return {"n":n,"df":n-1,"paired_mean":avg,"sample_sd":s,"se":se,"critical_t":float(critical),
            "ci95":[float(lower),float(upper)],"ci_half_width":float(half),"paper_precision_achieved":bool(half<=M/2),
            "one_interval_claims":endpoints,"any_improvement_supported":bool(tiny),"any_harm_supported":bool(lower>tol),
            "resolved_smaller_benefit":bool(tiny and half<=M/2),
            "classical_foil_priority_from_registered_rule_only":bool(tiny and center<=Fraction.from_float(-M)),
            "geometric_mean_paired_ppl_ratio":math.exp(avg),
            "seed_pairs_lower":sum(x<0 for x in data),"seed_pairs_higher":sum(x>0 for x in data),"seed_pairs_exact_tie":sum(x==0 for x in data),
            "leave_one_seed_out_means":[float((sum(data)-x)/(n-1)) for x in data],
            "zero_empirical_sidebar":("Observed sample has zero variation, nominal t interval collapses; report finite precision and seed sampling assumptions explicitly." if s==0 else None)}

def selftest():
    synthetic=[-.00090,-.00110,-.00080,-.00120,-.00095,-.00105,-.00085,-.00115]
    r=summarize(synthetic,8)
    assert r["any_improvement_supported"] and r["resolved_smaller_benefit"]
    assert r["one_interval_claims"]["original_M"]=="excludes_benefit_at_least_benchmark"
    assert not r["classical_foil_priority_from_registered_rule_only"]
    r=summarize([-2*M]*8,8)
    assert r["one_interval_claims"]["original_M"]=="supports_benefit_at_least_benchmark"
    assert r["one_interval_claims"]["revision_context"]=="excludes_benefit_at_least_benchmark" and r["classical_foil_priority_from_registered_rule_only"]
    r=summarize([M]*8,8);assert r["any_harm_supported"] and not r["any_improvement_supported"]
    r=summarize([0.]*8,8);assert not r["any_improvement_supported"] and r["one_interval_claims"]["original_M"]=="excludes_benefit_at_least_benchmark"
    assert assess_interval(-.003,-M,M)=="supports_benefit_at_least_benchmark"
    assert assess_interval(-M,0.,M)=="inconclusive_at_benchmark"
    try:summarize([0.]*7,8)
    except ValueError:pass
    else:raise AssertionError("Incomplete sample accepted")
    return "Synthetic sign, benchmark, foil, degeneracy and incompleteness checks passed."

if __name__=="__main__":
    print(selftest())
