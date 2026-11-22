"""Recompute paired-block timing estimates, saved storage and allocator peaks from native records."""
import gzip
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import types
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
import torch

from jacobian import ADAPTER,NATIVE_FILE,SAMPLE,SAMPLE_DIR,P0,TokenKey,blob,digest

TENSOR="9d0378ffa528438d03c7716f67548529788ac055"
R1SHA="8d75b72ba208ca83fe8a255305f0792e879a02d765206e8bfcc65a46bd1dd003"

def paired(a,b):
    a=np.array(a,dtype=float)
    b=np.array(b,dtype=float)
    assert len(a)==len(b) and len(a)>=1 and np.all(a>0) and np.all(b>0)
    ratios=a/b
    info={"blocks":len(a),"base_median":float(np.median(a)),"candidate_median":float(np.median(b)),
          "median_log_ratio_exp":float(np.exp(np.median(np.log(ratios)))),"base_over_candidate":ratios.tolist(),
          "faster_blocks":int(np.sum(ratios>1)),"bootstrap_95":None}
    if len(a)>=5:
        rng=np.random.default_rng(118041)
        indices=rng.integers(0,len(a),(10000,len(a)))
        boots=np.exp(np.median(np.log(ratios)[indices],axis=1))
        info["bootstrap_95"]=np.quantile(boots,[.025,.975]).tolist()
    return info


def memory(adapter,keys,st,te,r,dtype,backend):
    s=torch.tensor(st,dtype=dtype,requires_grad=True)
    t=torch.tensor(te,dtype=dtype)
    pairs=torch.tensor(P0,dtype=torch.long)
    stored={}
    logical=[]
    def pack(v):
        logical.append(v.numel()*v.element_size())
        if v.numel():
            p=v.untyped_storage()
            stored[p.data_ptr()]=p.nbytes()
        return v
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
        o=adapter.relation(s,t,pairs,keys=keys,repetitions=r,backend=backend)
        torch.autograd.grad(o.weighted_huber,s)
    return len(logical),sum(logical),sum(stored.values())


def tensor():
    raw=blob(TENSOR,"workstreams/tensor_networks/language_efficiency/evidence.json")
    assert digest(raw)=="2498c43d7875de3b028ec92bf6515a99e6569a7cd9e6cb072ef59aa73d8b748f"
    m=json.loads(raw)
    t={(a["repetitions"],a["dtype"].split(".")[-1],a["backend"]):a for a in m["timing"]}
    mem={(a["repetitions"],a["dtype"],a["backend"]):a for a in m["memory"]}
    adapter=types.ModuleType("frozen_tensor_memory")
    exec(compile(blob(ADAPTER,NATIVE_FILE),NATIVE_FILE,"exec"),adapter.__dict__)
    keys=[TokenKey(**v) for v in json.loads(blob(SAMPLE,SAMPLE_DIR+"evidence.json"))["keys"]]
    with np.load(io.BytesIO(blob(SAMPLE,SAMPLE_DIR+"fit_hidden.npz")),allow_pickle=False) as sample:
        st,te=sample["student"],sample["teacher"]
    result=[]
    for r in (1,2):
        for label in ("float32","float64"):
            arrays={}
            memory_rows=[]
            for name in ("dense","transfer"):
                entry=t[r,label,name]
                a=entry["block_means_s"]
                assert len(a)==10
                for v in a:
                    assert math.isclose(v["forward"]+v["reverse"],v["both"],rel_tol=2e-15)
                for phase in ("both","forward","reverse"):
                    arrays[name,phase]=[x[phase]*1000 for x in a]
                    assert math.isclose(np.median(arrays[name,phase])/1000,entry["median_s"][phase],rel_tol=2e-15)
                orig=mem[r,label,name]
                counters=memory(adapter,keys,st,te,r,getattr(torch,label),name)
                assert counters==tuple(orig[k] for k in ("autograd_saved_tensor_references","logical_saved_bytes","unique_underlying_saved_storage_bytes"))
                assert orig["peak_growth_bytes"] == orig["peak_after_bytes"]-orig["peak_before_bytes"]
                memory_rows.append({"name":name,"saved_graph_references":counters[0],"logical_bytes":counters[1],
                    "distinct_storage_bytes":counters[2],"fresh_process_peak_growth_bytes":orig["peak_growth_bytes"]})
            result.append({"depth":r,"dtype":label,"units":"ms per two-role Huber forward/raw student reverse",
                           "timing":{phase:paired(arrays["dense",phase],arrays["transfer",phase]) for phase in ("both","forward","reverse")},
                           "memory":memory_rows})
    return {"source":TENSOR,"raw_sha256":digest(raw),"rows":result}


def classical(root):
    raw=(root/"measurements.json").read_bytes()
    assert digest(raw)==R1SHA
    obj=json.loads(raw)
    result=[]
    for label,dtypes in obj["measurements"].items():
        for dtype,data in dtypes.items():
            info=data["timing"]
            impl=info["implementations"]
            plan=np.asarray(info["plan_preparation"]["block_samples"])
            candidate_results={}
            for name,d in impl.items():
                block=np.asarray(d["total"]["block_samples"])
                assert len(block)==obj["num_blocks"]
                assert np.allclose(np.asarray(d["forward"]["block_samples"])+np.asarray(d["backward"]["block_samples"]),block, rtol=1e-12,atol=1e-6)
                expected=block+plan*(name!="native")
                assert np.allclose(expected,d["with_one_plan_per_call"]["block_samples"],rtol=1e-12,atol=1e-6)
                base=np.asarray(impl["native"]["total"]["block_samples"])
                if name!="native":
                    candidate_results[name]={"one_use_ms":paired(base*1e-6,expected*1e-6),
                        "reused_ms":paired(base*1e-6,(block+plan/obj["batch_calls"])*1e-6)}
                mark=data["memory"][name]
                trace=(root/mark["raw_trace"]).read_bytes()
                assert digest(trace)==mark["raw_trace_sha256"]
                events=json.loads(gzip.decompress(trace))
                pre=sum(v[2] for v in events if v[1]==1)
                net=np.array([v[2] for v in events if v[1] in (2,4)],dtype=np.int64).cumsum()
                assert (pre,int(net[-1]),int(net.max()),len(events))==tuple(mark[k] for k in ("traced_preexisting_bytes","traced_net_bytes","traced_relative_cpu_allocation_peak_bytes","trace_events"))
            result.append({"panel":label,"dtype":dtype,"role_rows":data["role_rows"],
                           "occurrences":data["ordered_pair_occurrences"],"candidates":candidate_results})
    real=[v for v in result if v["panel"]=="real_fit_four_pairs"]
    accepted={n:statistics.geometric_mean(row["candidates"][n]["one_use_ms"]["candidate_median"] for row in real) for n in ("cached_bins","grouped_wire")
              if all(row["candidates"][n]["one_use_ms"]["candidate_median"]<row["candidates"][n]["one_use_ms"]["base_median"] for row in real)}
    choice=min(accepted,key=accepted.get,default=None)
    assert choice==obj["selected_candidate"]
    return {"code":obj["source_commit"],"raw_sha256":digest(raw),"winner":choice,"traces_recomputed":12,"rows":result}

if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps({"tensor":tensor(),"classical":classical(Path(sys.argv[1]))},indent=2))
