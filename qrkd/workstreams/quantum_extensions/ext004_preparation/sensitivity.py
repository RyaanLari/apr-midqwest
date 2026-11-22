"""Publish the pre-score secondary physical row mask. Score only sealed G2 correctness flags."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CFG=json.loads((ROOT/"configs/experiments/ext004_preparation.json").read_bytes())
G2="3dbbe2089fcc2df2c9abe7a5169ede93426e65705da220ef85afc19a3e0151b0"
SUR="3059c9f72dd2848a046def505504b8c9066dbf95a97461d015312a7ac3abd1d4"


def make():
    g=(HERE/"g2/components.json").read_bytes()
    s=subprocess.check_output(["git","show","4f80e6e:workstreams/tensor_networks/sur002/cohorts.json"])
    if (hashlib.sha256(g).hexdigest(),hashlib.sha256(s).hexdigest())!=(G2,SUR):
        raise ValueError("Changed source roster")
    g,s=json.loads(g),json.loads(s)
    cohorts={k:[r["rows"][0] for r in g[k]] for k in ("fit","development")}
    overlaps={k:{c:len(set(o)&set(s[k])) for c,o in cohorts.items()} for k in ("train","probes","quality")}
    if overlaps!={"train":{"fit":0,"development":0},"probes":{"fit":5,"development":0},"quality":{"fit":0,"development":789}}:
        raise ValueError("Independent membership counts changed")
    q=set(s["quality"])
    positions=[p for p,i in enumerate(cohorts["development"]) if i not in q]
    assert len(positions)==1259
    return {"g2_file_sha256":G2,"sur_file_sha256":SUR,"intersections":overlaps,"primary_ids":cohorts["development"],
            "subset_positions":positions,"subset_ids":[cohorts["development"][j] for j in positions],
            "primary_denominator":2048,"secondary_denominator":1259,"affected_primary_rules":0}


def estimates(receipt,correct):
    """Require shared row order, complete exact seed/arm panel, and boolean per-row flags."""
    from design import bounds
    if correct["ordered_g2_row_indices"]!=receipt["primary_ids"]:
        raise ValueError("Primary physical row order differs")
    panel=correct["correct"]
    if set(panel)!=set(CFG["arms"]):
        raise ValueError("Missing registered arms")
    hits={}
    positions=receipt["subset_positions"]
    for arm,by_seed in panel.items():
        if set(by_seed)!={str(s) for s in CFG["seeds"]}:
            raise ValueError("Missing registered seeds")
        hits[arm]=[]
        for seed in CFG["seeds"]:
            bits=by_seed[str(seed)]
            if len(bits)!=2048 or any(type(b) is not bool for b in bits):
                raise ValueError("Expected one correctness flag per primary row")
            hits[arm].append(sum(bits[i] for i in positions))
    output=[]
    for c in CFG["contrasts"]:
        for ref in c["comparators"]:
            child=c["candidate"]
            output.append({"contrast":c["id"],"candidate":child,"reference":ref,
                           "secondary":bounds(hits[child],hits[ref],1259,46)})
    assert len(output)==46
    return {"denominator":1259,"seeds":CFG["seeds"],"secondary_numerators":hits,
            "secondary_intervals":output,"decision_authority":"none"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--correctness",type=Path,help="Complete presealed primary G2 per-image flags")
    a=p.parse_args()
    r=make()
    result=estimates(r,json.loads(a.correctness.read_bytes())) if a.correctness else r
    with a.out.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
