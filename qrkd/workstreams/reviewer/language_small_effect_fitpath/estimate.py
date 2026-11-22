"""Independent paired, target-weighted fitting trajectory analysis from projected native rows."""
from fractions import Fraction
import math
from scipy.stats import t

KD="ordinary_kd"
AUX="row_l2_sparse_r1"
DEN={"early":10955,"middle":11124,"late":10897,"full":32976}
WINDOWS={"early":(0,42),"middle":(42,85),"late":(85,127),"full":(0,127)}


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def f(value):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError("Nonfinite/native numeric field")
    return Fraction.from_float(float(value))


def describe(values):
    require(len(values)==11,"All eleven paired training seeds must be present.")
    center=sum(values)/11
    variance=sum((x-center)**2 for x in values)/10
    sd=math.sqrt(float(variance))
    confidence_half=t.ppf(.975,10)*sd/math.sqrt(11)
    return {"paired_seed_count":11,"mean":float(center),"sd":sd,
            "descriptive_paired_t95":[float(center-confidence_half),float(center+confidence_half)],
            "lower":sum(x<0 for x in values),"higher":sum(x>0 for x in values),"ties":sum(x==0 for x in values),
            "leave_one_seed_out_mean_range":[float(min((11*center-x)/10 for x in values)),float(max((11*center-x)/10 for x in values))]}


def estimate(ordered_seeds, native, fitting):
    require(len(ordered_seeds)==len(set(ordered_seeds))==11,"Unexpected registered seed list")
    require(set(native)=={(seed,arm) for seed in ordered_seeds for arm in (KD,AUX)},"Duplicate/missing or extraneous study cell")
    per_arm={}; first_state={}
    for (seed,arm),rows in native.items():
        require(len(rows)==127 and all(len(v)==4 for v in rows),"127 observations of four native fields required")
        require([v[3] for v in rows]==fitting,"Per-step fitting owners differ")
        require(all(type(v[3]) is int and v[3]>0 for v in rows),"Invalid owned target count")
        first_state[(seed,arm)]=(f(rows[0][0]),f(rows[0][1]))
        terms={}
        for name,(start,end) in WINDOWS.items():
            sub=rows[start:end]
            den=sum(r[3] for r in sub)
            require(den==DEN[name],"Fixed denominator mismatch")
            ce=sum(f(r[0]) for r in sub)/den
            kl=sum(f(r[1]) for r in sub)/den
            require(ce>=0 and kl>=0,"Unexpected negative aggregate loss")
            terms[name]={"ce":ce,"t2kl":kl,"base":(ce+kl)/2}
        per_arm[(seed,arm)]=terms
    initial=[]
    for seed in ordered_seeds:
        s0=first_state[(seed,AUX)]; c0=first_state[(seed,KD)]
        initial.append({"seed":seed,"ce_numerator_difference":float(s0[0]-c0[0]),"t2kl_numerator_difference":float(s0[1]-c0[1])})
    metrics={}; prim={}; allseed={}
    for b in WINDOWS:
        metrics[b]={}
        for metric in ["ce","t2kl","base"]:
            reg=[per_arm[(seed,AUX)][b][metric] for seed in ordered_seeds]
            kd=[per_arm[(seed,KD)][b][metric] for seed in ordered_seeds]
            d=[a-c for a,c in zip(reg,kd,strict=True)]
            metrics[b][metric]={"ordinary_kd_mean":float(sum(kd)/11),"row_l2_mean":float(sum(reg)/11),"paired":describe(d)}
    for seed in ordered_seeds:
        allt={b:{m:per_arm[(seed,AUX)][b][m]-per_arm[(seed,KD)][b][m] for m in ["ce","t2kl","base"]} for b in WINDOWS}
        prim[seed]=allt["late"]["ce"]-allt["early"]["ce"]
        allseed[str(seed)]={b:{m:float(x) for m,x in c.items()} for b,c in allt.items()}
    return {"primary_late_minus_early_paired_ce":describe(list(prim.values())),
            "primary_per_seed":{str(k):float(v) for k,v in prim.items()},"initial_numerator_equality":initial,
            "per_window":metrics,"per_seed_per_window":allseed,
            "per_arm_steps_and_target_owners":{b:[hi-lo,DEN[b]] for b,(lo,hi) in WINDOWS.items()}}


def selftest(fitting):
    # Different denominators matter. Adding a known per-token perturbation only to late candidate CE has an exact effect.
    seeds=list(range(11))
    cells={}
    for seed in seeds:
        for arm in (KD,AUX):
            rows=[]
            for j,n in enumerate(fitting):
                base_ce=1+(j%3)
                add=Fraction(seed-3,32) if arm==AUX and j>=85 else 0
                rows.append([float((base_ce+add)*n),float(n/2),0.,n])
            cells[seed,arm]=rows
    result=estimate(seeds,cells,fitting)
    assert result["primary_late_minus_early_paired_ce"]["mean"]==2/32
    assert all(result["primary_per_seed"][str(seed)]==(seed-3)/32 for seed in seeds)
    cells[0,KD][0][3],cells[0,KD][1][3]=cells[0,KD][1][3],cells[0,KD][0][3]
    try:
        estimate(seeds,cells,fitting)
    except ValueError:
        pass
    else:
        raise AssertionError("Shifted first two owner counts accepted")
    return "All synthetic pair/effect/ownership checks passed."
