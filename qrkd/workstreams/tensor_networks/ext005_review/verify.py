"""Independent reconstruction and training replay for the EXT-005 cached-target pilot."""
import dataclasses, datetime, hashlib, json, math, os, random, statistics, subprocess, sys, time
from pathlib import Path
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import psutil
psutil.Process().cpu_affinity([2])
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd.cached_teacher_relation import TargetCache,TargetContext,cached_rbf_loss
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
Q="S02_dense_fidelity_4w_r2"
R="rbf_mean_squared_difference_v1"
C=json.loads((ROOT/"configs/experiments/ext005_bank_pilot.json").read_bytes())

def hashbytes(buf):
    return hashlib.sha256(buf).hexdigest()


def fp(p):
    return {"bytes":p.stat().st_size,"sha256":hashbytes(p.read_bytes())}


def read(p):
    return json.loads(p.read_bytes())


def bind(p,expected):
    assert fp(p)["sha256"]==expected, str(p)


def teacher_state(raw):
    angles=raw.reshape(8,4).sum(0)
    rotation=np.ones((1,1))
    for a in angles:
        c,s=np.cos(a/2),np.sin(a/2)
        rotation=np.kron(rotation,[[c,-s],[s,c]])
    middle=np.empty(16)
    for old in range(16):
        parity=0
        new=0
        for col in (3,2,1,0):
            parity^=(old>>col)&1
            new=2*new+parity
        middle[new]=rotation[old,0]
    return rotation@middle


def data(raw,bank,split,expected):
    manifest=read(bank/"manifest.json")
    meta=manifest["cohorts"][split]
    names=[meta["rows"], meta["pairs"], meta["students"]["0"], meta["teacher"]]
    for f in names:
        assert fp(bank/f)==manifest["files"][f]
    rows=read(bank/names[0])
    keys=tuple(r["key"] for r in rows)
    pair=np.load(bank/names[1],allow_pickle=False)
    n=len(keys)
    i,j=pair.T
    ranks=i*(2*n-i-1)//2+j-i-1
    assert list(ranks)==random.Random(meta["pair_seed"]).sample(range(math.comb(n,2)),meta["pair_count"])
    arrays=[]
    for fname in names[2:]:
        with np.load(bank/fname,allow_pickle=False) as f:
            assert tuple(f["keys"].tolist())==keys and np.all(f["valid"])
            arrays.append(f["values"].copy().astype(float).reshape(n,192))
    x,teacher=arrays
    teacher=teacher.reshape(n,32,6).mean(2)
    states=np.stack([teacher_state(v) for v in teacher])
    tquant=np.sum(states[i]*states[j],1)**2
    trbf=np.exp(-((teacher[i]-teacher[j])**2).sum(1)/32)
    keypairs=tuple((keys[a],keys[b]) for a,b in pair)
    canonical=tuple(tuple(sorted(ab)) for ab in keypairs)
    lookup={k:idx for idx,k in enumerate(canonical)}
    assert len(lookup)==len(pair)
    cache_info={}
    ref={}
    for kind,nums in [(Q,tquant),(R,trbf)]:
        path=raw/f"{split}-{kind}.json"
        original=read(path)
        ctx={"bank_sha256":C["bank_sha256"],"teacher_sha256":C["teacher_sha256"],"cohort":split,
             "view":"fixed-unit-scale-v1","layer":"trunk.relu3","preprocessing":C["teacher_preprocess"],"kernel":kind}
        assert original["context"]==ctx and original["schema"]=="qrkd-pair-targets-v1"
        ck=[(a,b) for a,b,y in original["targets"]]
        assert ck==sorted(lookup)
        err=max(abs(y-nums[lookup[a,b]]) for a,b,y in original["targets"])
        assert err<1e-11
        cache=TargetCache.load(path,sha256=expected[path.name]["sha256"],context=TargetContext(**ctx))
        a,b=keypairs[9]; u,v=keypairs[4]
        trace=cache.lookup([(b,a),(u,v),(a,b),(v,u)],context=cache.context,like=torch.empty(1,dtype=torch.float64,requires_grad=True))
        assert not trace.requires_grad and np.max(np.abs(trace.numpy()-nums[[9,4,9,4]]))<1e-11
        for fn in [lambda:TargetCache.load(path,sha256="0"*64,context=cache.context),
                   lambda:cache.lookup([(a,b)],context=dataclasses.replace(cache.context,teacher_sha256="1"*64),like=trace),
                   lambda:cache.lookup([(a,"missing-key")],context=cache.context,like=trace)]:
            try: fn()
            except (ValueError,KeyError): pass
            else: raise AssertionError("Invalid cache access accepted")
        cache_info[kind]={"entries":len(ck),"max_abs_vs_independent":float(err),"mean":float(nums.mean()),
                          "sample_sd":float(nums.std(ddof=1)),"verified_digest":fp(path)["sha256"]}
        ref[kind]=torch.from_numpy(nums)
        if kind==Q: quantum_cache=cache
    # Construct the target-label permutation independently in pair-index space.
    ordered=sorted(range(len(pair)),key=lambda idx:canonical[idx])
    shuffled=list(ordered)
    random.Random(C["permute_seed"]).shuffle(shuffled)
    perm=np.empty(len(ordered),dtype=np.int64)
    perm[ordered]=shuffled
    ref["perm"]=torch.from_numpy(tquant[perm].copy())
    assert np.array_equal(np.sort(ref["perm"].numpy()),np.sort(tquant))
    changed=sum(a!=b for a,b in zip(ordered,shuffled))
    info={"tables":cache_info,"permuted_changed_assignments":changed,"registered_pairs":len(pair),
          "teacher_tensor_sha256":hashbytes(teacher.tobytes()),"groups":len(rows)}
    return {"x":torch.from_numpy(x),"labels":torch.tensor([r["label"] for r in rows]),"keys":keys,
            "pairs":torch.from_numpy(pair.copy()),"semantic_pairs":keypairs,"T":ref,"cache":quantum_cache},info


def states32(z):
    n=len(z)
    angles=z.reshape(n,8,4).sum(1)
    one=torch.stack((torch.cos(angles/2),torch.sin(angles/2)),-1)
    # Tensor-product amplitudes, followed by inverse-prefix reindexing.
    v=one[:,0]
    for q in range(1,4):
        v=(v[:,:,None]*one[:,q,None,:]).reshape(n,-1)
    idx=torch.arange(16)
    v=v[:,idx^(idx>>1)]
    for q in range(4):
        c,s=one[:,q,0,None,None],one[:,q,1,None,None]
        lo,hi=v.reshape(n,2**q,2,-1).unbind(2)
        v=torch.stack((c*lo-s*hi,s*lo+c*hi),2).reshape(n,16)
    return v


def prediction(z,p,arm):
    if arm=="original_qrkd":
        v=states32(z)
        return (v[p[:,0]]*v[p[:,1]]).sum(1).square()
    d=z[p[:,0]]-z[p[:,1]]
    return torch.exp(-(d*d).mean(1))


def assigned(arm):
    return R if arm=="classical_target_rbf" else "perm" if arm=="permuted_quantum_target_rbf" else Q


def net(theta,x):
    z=torch.tanh(theta[0](x))
    return theta[1](z),z


def setup(seed):
    torch.manual_seed(seed)
    theta=nn.ModuleList([nn.Linear(192,32,dtype=torch.float64),nn.Linear(32,10,dtype=torch.float64)])
    h=hashlib.sha256()
    keys={("adapter" if k[0]=="0" else "head")+k[1:]:v for k,v in theta.state_dict().items()}
    for k in sorted(keys):
        h.update(k.encode()); h.update(keys[k].numpy().tobytes())
    return theta,h.hexdigest()


def manual_update(fit,items,draw):
    theta,initial=setup(C["seeds"][1])
    w,b=theta[0].weight.detach().numpy().copy(),theta[0].bias.detach().numpy().copy()
    hw=theta[1].weight.detach().numpy().copy()
    hb=theta[1].bias.detach().numpy().copy()
    x=fit["x"].numpy()
    z=np.tanh(x@w.T+b)
    pair=fit["pairs"].numpy()[draw]
    def derivative(pair,targets):
        diff=z[pair[:,0]]-z[pair[:,1]]
        k=np.exp(-np.sum(diff*diff,axis=1)/32)
        per=(-2/32/len(pair))*np.clip(k-targets,-1.,1.)[:,None]*k[:,None]*diff
        gz=np.zeros_like(z)
        np.add.at(gz,pair[:,0],per)
        np.add.at(gz,pair[:,1],-per)
        return ((gz*(1-z*z)).T@x)
    y=fit["T"][Q].numpy()[draw]
    reg=derivative(pair,y)
    ids=items.numpy()
    logits=z[ids]@hw.T+hb
    proba=np.exp(logits-logits.max(1,keepdims=True))
    proba/=proba.sum(1,keepdims=True)
    proba[np.arange(len(ids)),fit["labels"].numpy()[ids]]-=1
    pgrad=proba@hw*(1-z[ids]*z[ids])/len(ids)
    total=pgrad.T@x[ids]+C["lambda"]*reg
    actual_logits,actual_z=net(theta,fit["x"])
    cache=fit["cache"]
    occurrences=[fit["semantic_pairs"][idx] for idx in draw]
    loss=cached_rbf_loss(actual_z,fit["keys"],occurrences,cache,context=cache.context)
    grad,=torch.autograd.grad(loss,theta[0].weight,retain_graph=True)
    aux_err=float(np.max(np.abs(grad.numpy()-reg)))
    optimizer=torch.optim.Adam(theta.parameters(),lr=C["lr"])
    full=F.cross_entropy(actual_logits[items],fit["labels"][items])+C["lambda"]*loss
    full.backward()
    full_err=float(np.max(np.abs(theta[0].weight.grad.numpy()-total)))
    optimizer.step()
    # Adam first update with bias correction and epsilon after sqrt.
    pred=w-C["lr"]*total/(np.abs(total)+1e-8)
    step_err=float(np.max(np.abs(pred-theta[0].weight.detach().numpy())))
    independent=np.random.default_rng(198).normal(size=w.shape)
    independent/=np.linalg.norm(independent)
    def f(weight):
        e=np.tanh(x@weight.T+b)
        i,j=pair.T
        k=np.exp(-((e[i]-e[j])**2).mean(1))
        return np.mean(.5*(k-y)**2)
    h=2e-5
    fd=float((f(w+h*independent)-f(w-h*independent))/(2*h))
    fd_err=abs(fd-float(np.sum(reg*independent)))
    extra=np.array([9,4,9,4])
    pair2=fit["pairs"].numpy()[extra].copy()
    pair2[[1,2]]=pair2[[1,2],::-1]
    theta2,_=setup(C["seeds"][1])
    _,z2=net(theta2,fit["x"])
    occ=[(fit["keys"][i],fit["keys"][j]) for i,j in pair2]
    loss2=cached_rbf_loss(z2,fit["keys"],occ,cache,context=cache.context)
    g2,=torch.autograd.grad(loss2,theta2[0].weight)
    reverse_err=float(np.max(np.abs(g2.numpy()-derivative(pair2,fit["T"][Q].numpy()[extra]))))
    base=pgrad.T@x[ids]
    task_only=w-C["lr"]*base/(np.abs(base)+1e-8)
    assert max(aux_err,full_err,step_err,reverse_err)<2e-11 and fd_err<2e-9
    assert np.linalg.norm(reg)>1e-8 and np.linalg.norm(pred-task_only)>1e-6
    return {"seed":C["seeds"][1],"step":1,"init_sha256":initial,"relation_grad_norm":float(np.linalg.norm(reg)),
            "total_grad_err":full_err,"relation_grad_err":aux_err,"actual_adam_step_err":step_err,
            "actual_step_norm":float(np.linalg.norm(theta[0].weight.detach().numpy()-w)),
            "update_delta_from_task_only":float(np.linalg.norm(pred-task_only)),
            "relation_directional_fd":fd,"fd_error":fd_err,"reversed_repeated_error":reverse_err}


def replay(seed,arm,fit,valid,items,draws,record):
    theta,initial=setup(seed)
    assert initial==record["init_sha256"]
    optimizer=torch.optim.Adam(theta.parameters(),lr=C["lr"])
    for items0,draw in zip(items,draws):
        optimizer.zero_grad()
        logits,z=net(theta,fit["x"])
        loss=F.cross_entropy(logits[items0],fit["labels"][items0])
        if arm!="task":
            k=prediction(z,fit["pairs"][draw],arm)
            target=fit["T"][assigned(arm)][draw]
            loss+=C["lambda"]*.5*(k-target).square().mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits,z=net(theta,valid["x"])
        k=prediction(z,valid["pairs"],arm)
        residual=k-valid["T"][assigned(arm)]
        metrics={"correct":int((logits.argmax(1)==valid["labels"]).sum()),"ce":F.cross_entropy(logits,valid["labels"]).item(),
                 "assigned_target_huber":.5*residual.square().mean().item(),
                 "quantum_target_mse":(k-valid["T"][Q]).square().mean().item()}
    compare={k:abs(v-record["final"]["validation"][k]) for k,v in metrics.items()}
    assert compare["correct"]==0 and max(compare.values())<2e-7,(arm,seed,metrics,compare)
    return {"seed":seed,"arm":arm,"independent_metrics":metrics,"abs_replay_errors":compare,
            "recorded_train_s":record["train_seconds"],"final_sha256_recorded":record["final_sha256"]}


def main(canon,output):
    raw=canon/"artifacts/EXT-005-V1-20261122"
    bank=canon/"artifacts"/C["bank"]
    output.mkdir(parents=True,exist_ok=False)
    utc=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
    record={"id":"EXT-005-TN-R1-20261122","commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "clean":not subprocess.check_output(["git","status","--porcelain"],text=True).strip(),
            "pid":os.getpid(),"torch":torch.__version__,"numpy":np.__version__,"start":utc(),"status":"running"}
    t=time.perf_counter()
    try:
        retained=read(ROOT/"research/evidence/retained/EXT-005-V1-20261122.json")["files"]
        originals={f.name:fp(f) for f in raw.iterdir() if f.is_file()}
        assert len(originals)==6 and originals==retained
        bind(bank/"manifest.json",C["bank_sha256"])
        assert read(bank/"manifest.json")["models"]["teacher"]["checkpoint_sha256"]==C["teacher_sha256"]
        record["canonical_raw"]=originals
        measurements=read(raw/"measurements.json")
        fit,fit_info=data(raw,bank,"fit",retained)
        valid,val_info=data(raw,bank,"validation",retained)
        assert not set(fit["keys"]).intersection(valid["keys"])
        record["cache"]={"fit":fit_info,"validation":val_info}
        for group,info in [("fit",fit_info),("validation",val_info)]:
            assert info["permuted_changed_assignments"]==measurements[group+"_cache"]["permuted_changed_occurrences"]
        items=torch.randint(len(fit["x"]),(64,32),generator=torch.Generator().manual_seed(C["order_seed"]))
        draws=torch.randint(len(fit["pairs"]),(64,32),generator=torch.Generator().manual_seed(C["pair_seed"]))
        for value,key in [(items,"image_draw_sha256"),(draws,"pair_draw_sha256")]:
            record[key]=hashbytes(value.numpy().tobytes())
            assert record[key]==measurements[key]
        record["first_step"]=manual_update(fit,items[0],draws[0].numpy())
        original={(r["seed"],r["arm"]):r for r in measurements["training"]}
        assert len(original)==15
        record["replays"]=[]
        for seed in C["seeds"]:
            for arm in C["arms"]:
                row=original[seed,arm]
                assert row["online_teacher_fidelity_occurrences"]==0
                assert row["training_cache_occurrences"]==(0 if arm=="task" else 2048)
                assert row["online_student_fidelity_occurrences"]==(2048 if arm=="original_qrkd" else 0)
                record["replays"].append(replay(seed,arm,fit,valid,items,draws,row))
            print("completed seed",seed,flush=True)
        timing=measurements["relation_timing"]
        med={k:statistics.median(v) for k,v in timing["per_repeat_seconds"].items()}
        assert med==timing["median_seconds"] and len(set(draws[0].tolist()))==timing["distinct_target_pairs"]==31
        record["timing"]={"recorded_microcost_median_s":med,"ratio":med["original_qrkd"]/med["quantum_target_rbf"],
            "recorded_total_loop_s":sum(row["train_seconds"] for row in original.values()),
            "recorded_median_loop_s_by_arm":{arm:statistics.median(original[s,arm]["train_seconds"] for s in C["seeds"]) for arm in C["arms"]}}
        assert all(fp(raw/f)==v for f,v in originals.items())
        record["status"]="passed"
    finally:
        record.update(end=utc(),wall_s=time.perf_counter()-t,peak_process_working_set=psutil.Process().memory_info().peak_wset,
                      device="cpu",affinity=psutil.Process().cpu_affinity(),threads=torch.get_num_threads())
        (output/"review.json").write_bytes((json.dumps(record,indent=2,allow_nan=False)+"\n").encode())
        print(record["status"],output)
if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
