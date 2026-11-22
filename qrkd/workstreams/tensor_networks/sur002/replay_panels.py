"""Reconstruct first preregistered seed snapshots and retain authentic held-out trajectory feature panels."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import run_surrogate_trials as rt
from qrkd import surrogate_trial as st

refpath=ROOT/"workstreams/reviewer/sur001/verify.py"
spec=importlib.util.spec_from_file_location("upstream_sur001_independent",refpath)
reference=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def pull(work,model,view,out,prefix):
    ids=work.cohorts["probes"]
    x=work.images(ids,view=="shifted")
    with torch.no_grad():
        _,s=model.forward_features(x)
        _,t=work.teacher.forward_features(x)
    arrays={"student":s,"teacher":t}
    record={}
    pairs=torch.tensor(work.cohorts["probe_pairs"])
    for role,val in arrays.items():
        path=out/(("teacher" if role=="teacher" else prefix)+"."+view+".npz")
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                assert np.array_equal(val.numpy(),data["tap"])
        else:
            np.savez_compressed(path,ids=np.array(ids),tap=val.numpy(),pairs=pairs.numpy())
        a=val[pairs[:,0]].detach().double().requires_grad_()
        b=val[pairs[:,1]].detach().double().requires_grad_()
        k=(reference.state(a).conj()*reference.state(b)).sum(1).abs().square()
        ga,gb=torch.autograd.grad(k.sum(),(a,b))
        current,g=st.paired_jacobian(val,pairs,work.maps["STRUCT"][role])
        ke=(current-k.detach()).abs().max().item()
        ge=(g-torch.cat((ga.flatten(1),gb.flatten(1)),1)).abs().max().item()
        assert ke<=1e-10 and ge<=1e-9
        record[role]={"raw":path.name,"tap_sha256":hashlib.sha256(val.numpy().tobytes()).hexdigest(),
                      "independent_value_abs_error":ke,"independent_raw_vjp_abs_error":ge}
    return record


def replay(work,cond,arm,out):
    seed=rt.CFG["seeds"][0]
    receipt=rt.read(work.raw/f"{cond}.{seed}.{arm}.json")
    tape=rt.read(work.raw/f"tape.{seed}.json")
    model=st.model_for(cond=="wide_switch",rt.streams(seed,"init"))
    assert rt.model_digest(model)==receipt["init"]
    optim=torch.optim.Adam(model.parameters(),**rt.cv.ADAM)
    maps=work.maps["NY16"] if arm=="ONLINE16" else work.maps["STRUCT"]
    records=[]
    def checkpoint(k):
        prefix=f"{cond}.{arm}.step{k}"
        expected=receipt["init"] if k==0 else (receipt["final_state"] if k==128 else
                 next(x["student_state"] for x in receipt["refresh"] if x["checkpoint"]==k))
        assert rt.model_digest(model)==expected
        records.append({"step":k,"student_state":expected,"views":{v:pull(work,model,v,out,prefix) for v in ("clean","shifted")}})
    checkpoint(0)
    for entry in tape:
        step=entry["step"]
        ids=entry["ids"]
        x=work.images(ids,cond!="native_clean" and step>=65)
        labels=work.inputs.data.labels[torch.tensor(ids)]
        optim.zero_grad(set_to_none=True)
        logits,s=model.forward_features(x)
        with torch.no_grad():tlog,t=work.teacher.forward_features(x)
        ce=torch.nn.functional.cross_entropy(logits,labels)
        kd=rt.baselines.output_kd(logits,tlog,temperature=2.)
        loss=.5*ce+.5*kd+.025*st.loss(s,t,torch.tensor(entry["pairs"]),torch.tensor(entry["group_pairs"]),arm,maps,work.reg["losses"])
        assert loss.item()==receipt["updates"][step-1]["objective"]
        loss.backward()
        optim.step()
        if step in rt.CFG["probe_steps"]:
            checkpoint(step)
        if arm=="ONLINE16" and step in rt.CFG["refresh_after"]:
            pairs=rt.read(work.raw/f"{cond}.{seed}.{arm}.json")["refresh"]
            chosen=next(r for r in pairs if r["checkpoint"]==step)
            indices=[i for row in tape[step-2:step] for i in row["ids"][:8]]
            assert chosen["ids"]==indices
            mx=torch.cat([work.images(row["ids"][:8],cond!="native_clean" and row["step"]>=65) for row in tape[step-2:step]])
            with torch.no_grad():ss=model.forward_features(mx)[1];tt=work.teacher.forward_features(mx)[1]
            maps={role:st.refit_map(val)[0] for role,val in (("student",ss),("teacher",tt))}
            saved=torch.load(work.raw/"states"/f"{cond}.{seed}.{arm}.refresh{step}.pt",weights_only=True)
            for role,m in maps.items():
                assert all(torch.equal(val,saved[role][key]) for key,val in m.state_dict().items())
    return records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("canonical",type=Path)
    parser.add_argument("raw",type=Path)
    args=parser.parse_args()
    out=args.raw/"panels"
    out.mkdir(exist_ok=False)
    rt.PROCESS.cpu_affinity([rt.CFG["compute_cpu"]])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    work=rt.Study(args.canonical,args.raw,training=True)
    results={}
    for cond in rt.CFG["arms"]:
        for arm in ("STRUCT","ONLINE16"):
            results[cond+"/"+arm]=replay(work,cond,arm,out)
    rt.save(out/"replay.json",{"identity":rt.identity(),"seed":rt.CFG["seeds"][0],"trajectory_arms":6,
            "replayed_updates":768,"cells":results,"independent_matrix_reference":rt.sha(refpath),"wall":time.perf_counter()-start})
    print("verified 6 replays, 768 optimizer steps and 30 exact checkpoint hashes")


if __name__=="__main__":
    main()
