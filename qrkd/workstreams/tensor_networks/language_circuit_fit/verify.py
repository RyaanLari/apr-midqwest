"""Audit the saved result using the signed tap arrays and disjoint parameter-layer sums."""
from hashlib import sha256
import json
from math import fsum,isclose,sqrt
from pathlib import Path
from statistics import median

def check(a,b,rel=5e-12,ab=1e-18):
    assert isclose(a,b,rel_tol=rel,abs_tol=ab),(a,b)

def main():
    path=Path(__file__).with_name("observed.json")
    assert sha256(path.read_bytes()).hexdigest()=="afa0b6ba1d8788d42be20423a1dd0fd1767b8916819058935b16bd76a46709bc"
    r=json.loads(path.read_bytes())
    vals=[]
    for state,row in r["states"].items():
        gg=list(row["layers"].values()); whole=row["whole"]
        for suffix in ("kd","r1","r2"):
            i="norm_"+suffix
            check(sqrt(fsum(x[i]**2 for x in gg)),whole[i])
        for x,y in (("kd","r1"),("kd","r2"),("r1","r2")):
            suffix=x+"_"+y
            dot=fsum(l["dot_"+suffix] for l in gg)
            check(dot,whole["dot_"+suffix])
            check(dot/(whole["norm_"+x]*whole["norm_"+y]),whole["cos_"+suffix])
        vals.append(whole["cos_r1_r2"])
        v=[]
        for k in ("1","2"):
            comp=row["relations"][k]
            a=[item for b in comp["raw_signed_values"] for item in b]
            assert len(a)==4*384
            v.append(a)
            check(sqrt(fsum(x*x for x in a)),comp["raw_norm"],1e-6)
            e=[s-t for s,t in zip(comp["student_scores"],comp["teacher_scores"],strict=True)]
            assert e[0]==e[2] and all(abs(x)<1 for x in e)
            check(.5*fsum(x*x for x in e)/4,comp["loss"],3e-4)
        cross=fsum(x*y for x,y in zip(*v,strict=True))
        check(cross/sqrt(fsum(x*x for x in v[0])*fsum(x*x for x in v[1])),row["raw_r1_r2_cos"])
    med=median(vals)
    check(med,r["pilot_screen"]["median_cosine"])
    assert (med<=.95)==r["pilot_screen"]["pass"]==False
    print(f"Recomputed from disjoint layers and signed tap entries: median={med:.12f}, eligible={med<=.95}")

if __name__=="__main__":
    main()
