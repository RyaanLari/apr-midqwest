"""Two-stage APX-001 execution. Late access requires an immutable development decision."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import psutil
psutil.Process().cpu_affinity([2])
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd.feature_bank import TrajectoryBank
from qrkd import truncated_mps as tn
from atlas import approximate,dense_reference,pair_metrics,summarize,loss_grad_snapshot

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
CFG=json.loads((ROOT/"configs/experiments/apx001_a1.json").read_bytes())
COST=[]

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,obj):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(obj,f,indent=1,allow_nan=False,default=lambda i:i.item() if isinstance(i,np.generic) else str(i))
        f.write("\n")

def bounded_call(fn, *args):
    t=time.perf_counter()
    c=time.process_time()
    result=fn(*args)
    return result,{"elapsed_s":time.perf_counter()-t,"cpu_s":time.process_time()-c}

def evaluate(raw, pp, kind, mode, local_n=None):
    params=CFG["kernel_grid"][mode]
    spec=tn.KernelSpec(local_n or CFG["n"],params["repetitions"],params["measurement"])
    (k,g,ent),ref_cost=bounded_call(dense_reference,raw,pp,kind,spec)
    ref_cost.update(exact_oracle_pairs=len(pp),exact_oracle_pair_vjps=len(pp),occurrence_endpoint_rows=2*len(pp))
    all_caps={}
    for budget in params["caps"]:
        (kv,grad,ends,metadata),cost=bounded_call(approximate,raw,pp,kind,spec,budget,CFG["cutoff_guard"])
        rr=[pair_metrics(k[i],g[i],ent[i],kv[i],grad.get(i),ends[i],CFG) for i in range(len(pp))]
        for i,r in enumerate(rr):
            r["ordered_indices"]=pp[i].tolist()
        if metadata["path"]=="structure_exact_v1":
            assert max(r["abs_k"] for r in rr)<CFG["exact_parity_atol_value"]
            assert len(grad)==len(rr) and max(r["grad_linf"] for r in rr)<CFG["exact_parity_atol_grad"]
        all_caps[str(budget)]={"rows":rr,"cost":{**cost,**metadata}}
    return {"exact_cost":ref_cost,"caps":all_caps}

def controls():
    records=[]
    pp=np.array([[0,1]],dtype=np.int64)
    for tag,mode,x,n in [
        ("near_product","f2",[[.001,.002,-.004,.01],[.02,.03,-.04,.01]],4),
        ("generic_high_angle","f2",[[1.47,-.12,.3,-.25],[.2,1.35,-.92,.48]],4),
        ("at_cutoff","p1",[[np.pi/2,0],[0,0]],2),
        ("near_cutoff_below_guard","p1",[[np.pi/2+1.e-12,0],[0,0]],2),
        ("in_manifold_null","f2",[[.1,.35,-.27,.22,.3,.17,-.2,.09],[-.3,.27,.09,.5,.7,-.61,.33,-.21]],4),
        ("zero_discard_tangent","f2",[[0,np.pi/6],[np.pi/4,np.pi/2]],2)]:
        raw=torch.tensor(x,dtype=torch.float64)
        data=evaluate(raw,pp,"control",mode,n)
        item={"case":tag,"mode":mode,"features":x,"n":n,"result":data}
        if tag in ("in_manifold_null","zero_discard_tangent"):
            spec=tn.KernelSpec(n,2)
            ek,eg,_=dense_reference(raw,pp,"control",spec)
            ak,ag,_,_=approximate(raw,pp,"control",spec,1,CFG["cutoff_guard"])
            if tag=="zero_discard_tangent":
                item.update(exact_dx0=float(eg[0,0]),cap1_dx0=float(ag[0][0]))
                assert abs(ek[0]-1/8)<1.e-12 and abs(ak[0]-1/8)<1.e-12
                assert abs(item["exact_dx0"]-3/8)<1.e-12 and abs(item["cap1_dx0"]-3/16)<1.e-12
            else:
                item.update(exact_null=float(eg[0,0]-eg[0,n]),cap1_null=float(ag[0][0]-ag[0][n]))
                assert abs(item["exact_null"])+abs(item["cap1_null"])<1.e-12
        if "cutoff" in tag:
            assert not data["caps"]["1"]["rows"][0]["gradient_supported"]
        records.append(item)
    return records

def decision(data):
    answer={}
    t=CFG["select"]
    for kind in CFG["student_steps"]:
        answer[kind]={}
        for mode in t["eligible_kernels"]:
            results=[]
            for b in CFG["kernel_grid"][mode]["caps"]:
                chosen=[v["summary"] for v in data if v["modality"]==kind and v["cohort"]=="validation"
                         and v["mode"]==mode and v["bond"]==b]
                assert len(chosen)==3  # one fixed teacher and two student checkpoints
                ok=all(s["pairs"]==s["derivatives"] and s["q"]["abs_k"]["p95"]<=t["max_value_p95"]
                       and s["q"]["relative_grad"]["p95"]<=t["max_grad_relative_p95"]
                       and s["selection_cos_p05"]>=t["min_cosine_p05"] for s in chosen)
                results.append({"bond":b,"passes":ok,"max_p95_abs_k":max(z["q"]["abs_k"]["p95"] for z in chosen),
                                "max_p95_rel_g":max((z["q"]["relative_grad"]["p95"] for z in chosen if z["derivatives"]),default=None),
                                "min_p05_cos":min((z["selection_cos_p05"] for z in chosen if z["derivatives"]),default=None),
                                "min_coverage":min(z["derivatives"]/z["pairs"] for z in chosen)})
            selected=min(v["bond"] for v in results if v["passes"])
            answer[kind][mode]={"validated_bond":selected,"failure_stress_bond":None if results[0]["passes"] else 1,"all":results}
    return answer


def stage(which,canon,out):
    assert which in ("development","late")
    before=subprocess.check_output(["git","status","--porcelain"],text=True).strip()
    assert not before, "Run from clean scientific commit"
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if which=="development":
        out.mkdir(parents=True,exist_ok=False)
        (out/"cells").mkdir()
    else:
        dev=json.loads((out/"development.json").read_bytes())
        assert dev["status"]=="passed" and dev["commit"]==commit
        assert sha(out/"selection.json")==dev["selection_sha256"]
    record={"id":"APX-001-A1-20261122","stage":which,"commit":commit,"clean":True,
            "config_sha256":sha(ROOT/"configs/experiments/apx001_a1.json"),"protocol_sha256":sha(ROOT/"research/protocols/APX-001-A1.md"),
            "pid":os.getpid(),"start":utc(),"device":"CPU","cpu_affinity":psutil.Process().cpu_affinity(),"dtype":"float64",
            "torch":torch.__version__,"numpy":np.__version__,"threads":torch.get_num_threads(),"interop":torch.get_num_interop_threads(),
            "cells":[],"status":"running","physical_shots":0}
    if which=="late":
        record["selection_sha256_before_access"]=sha(out/"selection.json")
    indexes=[]
    producer=json.loads((ROOT/"research/evidence/BANK-001-B1.json").read_bytes())
    t0,c0=time.perf_counter(),time.process_time()
    try:
        if which=="development":
            write(out/"controls.json",controls())
        for kind,capture in zip(("mnist","wikitext"),producer["captures"],strict=True):
            bank=TrajectoryBank(canon/capture["canonical_relative"],expected_manifest_sha256=capture["manifest_sha256"])
            cohorts=("fit","validation") if which=="development" else ("late",)
            for cohort in cohorts:
                purpose={"fit":"fit","validation":"validate","late":"late_score"}[cohort]
                steps=bank.steps[:{"fit":1,"validation":2,"late":3}[cohort]]
                fixed={}
                for step in steps:
                    cell=bank.load(cohort,step,purpose=purpose)
                    pp=cell.pairs[:CFG["pairs_per_cell"]].copy()
                    endpoints=[(cell.keys[i],cell.keys[j]) for i,j in pp]
                    for role,raw0 in ([("teacher",cell.teacher)] if step==steps[0] else [])+[("student",cell.student)]:
                        raw=torch.from_numpy(np.array(raw0,dtype=np.float64))
                        for mode in CFG["kernel_grid"]:
                            ev=evaluate(raw,pp,kind,mode)
                            key=f"{kind}-{cohort}-{role}-{step:03}-{mode}"
                            envelope={"modality":kind,"cohort":cohort,"role":role,"step":step if role=="student" else "frozen",
                                      "mode":mode,"bank_manifest":capture["manifest_sha256"],"bank_role_array_sha256":hashlib.sha256(raw0.tobytes()).hexdigest(),
                                      "endpoint_keys":endpoints,"start_pair_index":0,"pairs":len(pp),
                                      "raw_coordinate_width":int(np.prod(raw0.shape[1:])),"exact_cost":ev["exact_cost"],"caps":ev["caps"]}
                            for budget,measure in ev["caps"].items():
                                if role=="teacher":
                                    fixed[mode,budget]=measure["rows"]
                                else:
                                    for s,t in zip(measure["rows"],fixed[mode,budget],strict=True):
                                        loss_grad_snapshot(s,t)
                                summary=summarize(measure["rows"],CFG)
                                indexes.append({**{k:envelope[k] for k in ("modality","cohort","role","step","mode")},
                                                "bond":int(budget),"summary":summary,"cost":measure["cost"]})
                            f=out/"cells"/(key+".json")
                            write(f,envelope)
                            record["cells"].append({"name":f.relative_to(out).as_posix(),"sha256":sha(f)})
                    print(which,kind,cohort,step,"complete",flush=True)
        ix=out/(which+"-summaries.json")
        write(ix,indexes)
        record["summaries_sha256"]=sha(ix)
        if which=="development":
            write(out/"selection.json",{"frozen_at":utc(),"from_stage":which,"commit":commit,
                  "input_summary_sha256":sha(ix),"rule":CFG["select"],"selected":decision(indexes)})
            record["selection_sha256"]=sha(out/"selection.json")
        record["status"]="passed"
    finally:
        record.update(end=utc(),wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-c0,
                      peak_working_set_bytes=psutil.Process().memory_info().peak_wset)
        write(out/(which+".json"),record)

if __name__=="__main__":
    stage(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
