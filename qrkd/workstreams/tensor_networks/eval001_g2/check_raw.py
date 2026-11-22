"""Read-only NumPy reconstruction of the 93 token losses and all full-vocabulary maxima."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def shafile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def direct_nll(logits,token):
    v=logits.astype(np.float64,copy=False)
    high=np.max(v)
    return float(high+np.log(np.sum(np.exp(v-high),dtype=np.float64))-v[token])


def analyze(raw):
    fixture=read(Path(__file__).with_name("fixture.json"))
    docsets={c["document_id"]:c for c in fixture["cases"]}
    result={}
    for prec in ("fp64","fp32"):
        root=raw/prec
        result[prec]={"process":read(root/"run.json"),"lanes":{}}
        for lane in ("train","dev"):
            s=read(root/(lane+".json"))
            own=[c for c in docsets.values() if c["lane"]==lane]
            expected={(c["document_id"],i) for c in own for i in range(1,len(c["tokens"]))}
            losses={"packed":[],"segmented":[]}
            reconstructed={}
            formula_max=0.
            maximum=0.
            active_positions=0
            for row in s["rows"]:
                row_id=row["row"]
                arrays={mode:np.load(root/f"{lane}.row{row_id}.{mode}.npy",mmap_mode="r",allow_pickle=False) for mode in losses}
                a,b=arrays.values()
                for i,seg in enumerate(row["segment_ids"]):
                    if seg is None:
                        assert np.count_nonzero(a[i])==np.count_nonzero(b[i])==0
                        continue
                    active_positions+=1
                    maximum=max(maximum,float(np.abs(a[i]-b[i]).max()))
                    key=row["target_keys"][i]
                    if key is None:
                        continue
                    doc,j=key
                    assert row["segment_ids"][i-1]==seg and row["input_ids"][i]==docsets[doc]["tokens"][j]
                    source=docsets[doc]["tokens"]
                    ends=[min(len(source),12)]
                    while ends[-1]<len(source):
                        ends.append(min(len(source),ends[-1]+5))
                    start=max(0,next(x for x in ends if j<x)-12)
                    actual=row["input_ids"][i-row["position_ids"][i]:i]
                    assert source[start:j]==actual and (doc,j) not in reconstructed
                    score={mode:direct_nll(arr[i-1],source[j]) for mode,arr in arrays.items()}
                    reconstructed[doc,j]=score
                    for mode in losses:
                        losses[mode].append(score[mode])
            for rec in s["target_trace"]:
                key=tuple(rec["key"])
                for mode in losses:
                    formula_max=max(formula_max,abs(reconstructed[key][mode]-rec[mode+"_nll"]))
            assert set(reconstructed)==expected and len(reconstructed)==len(s["target_trace"])
            maximum_nll=max(abs(v["packed"]-v["segmented"]) for v in reconstructed.values())
            assert maximum==s["max_active_logit_abs_error"] and formula_max<=2e-12
            sums={mode:math.fsum(vals) for mode,vals in losses.items()}
            for mode,total in sums.items():
                assert abs(total-s["public_score_plan"][mode]["total_nll"])<=1e-10
            result[prec]["lanes"][lane]={"targets":len(expected),"active_logit_positions":active_positions,
               "all_vocab_coordinates":active_positions*a.shape[-1],"nll_numerators":sums,"packed_mean_nll":sums["packed"]/len(expected),
               "packed_ppl":math.exp(sums["packed"]/len(expected)),"max_active_logit_error":maximum,
               "max_target_nll_error":maximum_nll,"max_numpy_vs_torch_per_token_diff":formula_max,
               "max_packed_vs_independent_stock_active_logit":s["max_independent_stock_active_logit_abs_error"],
               "checks":s["checks"],"perturbation_maxima":{k:v["max"] for k,v in s["mutations"]["deltas"].items()},
               "wrong_2d_max_nll_change":s["mutations"]["wrong_mask_nll_max"],
               "per_excerpt_targets":{c["document_id"]:len(c["tokens"])-1 for c in own}}
        lanes=result[prec]["lanes"]
        n=sum(v["targets"] for v in lanes.values())
        total=math.fsum(v["nll_numerators"]["packed"] for v in lanes.values())
        result[prec]["pooled_diagnostic"]={"total_nll":total,"targets":n,"mean_nll":total/n,"perplexity":math.exp(total/n)}
    inventory={str(p.relative_to(raw)).replace("\\","/"):{"sha256":shafile(p),"bytes":p.stat().st_size} for p in sorted(raw.rglob("*")) if p.is_file()}
    return {"raw_name":raw.name,"files":inventory,"bytes":sum(v["bytes"] for v in inventory.values()),"results":result}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_bytes((json.dumps(analyze(a.raw),indent=1)+"\n").encode())
