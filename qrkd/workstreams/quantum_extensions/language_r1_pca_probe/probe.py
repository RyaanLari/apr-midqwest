"""Single-thread, no-model W2-PCA-R1-PROBE. Requires NumPy, CPU Torch and psutil."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[variable]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np
import psutil
import torch

SOURCE="746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d"
PREFIX="handoff/language-minilm-v1/peer/fit-only-alternative/"
PROTOCOL="3ee695c6b75d35c6fa087d17a176a62b5987017e"
PINS={"LOCAL-ARRAYS.json":"a33c40af61918a1297d90ddbecdea9d2d0af1c7b6c1938836b0f6c19137dd8cb",
      "enrollment.json":"5028b4590708cc6837ba56f523588f68b55eb0117cd6fcc9a79c07a64cc07091",
      "run.json":"c8b48680f0ce2d9415683d0a0fe37b195cdf7c5a83dac99006ae51a050c2338f"}
ROLES={"student":384,"teacher":768}
PAIRS=((0,1),(1,2),(0,1),(2,3))
TOL=1e-10


def sha(value): return hashlib.sha256(value).hexdigest()


def digest_array(x): return sha(np.asarray(x,dtype="<f8",order="C").tobytes())


def json_hash(v): return sha(json.dumps(v,separators=(",",":"),sort_keys=True).encode())


def read_git(repo,name,expected):
    data=subprocess.check_output(["git","-C",str(repo),"show",SOURCE+":"+PREFIX+name])
    if sha(data)!=expected: raise ValueError(f"Unregistered bytes in {name}")
    return json.loads(data)


def inputs(repo,archives):
    registry,pins,run=(read_git(repo,n,h) for n,h in PINS.items())
    batches={b["actual_zero_based"]:b for b in pins["batches"]}
    assert sorted(batches)==[10,34,52,73,94,115] and run["enrollment_sha256"]==PINS["enrollment.json"]
    assert run["optimizer_updates"]==0 and run["device"]=="cpu" and not run["torch_cuda_initialized"]
    assert run["fit_teacher_weight_sha256_verified"]==pins["teacher_weight_sha256_required"]
    assert run["fit_student_tensor_sha256_verified"]==pins["student_initialized_tensor_sha256_required"]
    receipts={row["index"]:read_git(repo,row["file"],row["sha256"]) for row in run["cases"]}
    checked={}
    def load(index):
        r=receipts[index]["fit_only_hidden_and_full_vjps"]
        name=r["file"]
        original=registry["array_files"][name]
        data=(archives/name).read_bytes()
        assert sha(data)==original["sha256"]==r["sha256"] and len(data)==original["bytes"]==r["bytes"]
        out={}
        with np.load(BytesIO(data),allow_pickle=False) as f:
            for role,width in ROLES.items():
                x=f[role+"_hidden"]
                assert list(x.shape)==[*batches[index]["batch_shape"],width] and x.dtype.str=="<f4"
                assert np.isfinite(x).all() and sha(x.tobytes())==r[role+"_hidden_sha256"]
                out[role]=x
        assert index not in checked
        checked[index]={"file":name,"bytes":len(data),"sha256":r["sha256"]}
        return out
    metadata=dict(source_commit=SOURCE,source_sha256=PINS,fit_file_sha256=pins["fit_file_sha256"],
                  fit_tape_sha256=pins["fit_tape_sha256"],student_seed=pins["student_seed"],
                  initialized_student=run["fit_student_tensor_sha256_verified"],
                  pretrained_teacher=run["fit_teacher_weight_sha256_verified"])
    return batches,load,checked,metadata


def owned(batch):
    for slot,w in enumerate(batch["full_B4"]):
        assert w["epoch"]==0 and w["document_id"].startswith("wikitext2:train:")
        for offset in range(w["first_owned"]-1,w["end"]-1):
            loc=offset-w["start"]
            assert 0<=loc<w["end"]-w["start"]-1<=batch["batch_shape"][1]-1
            yield slot,loc,(w["document_id"],offset)


def native(width):
    b=width//32
    wire=np.arange(width)//b%4
    return np.zeros(width),np.array(wire[:,None]==np.arange(4)[None,:],dtype="float64")/math.sqrt(width/4)


def fit(batches,loader,ids):
    seen=set()
    ordering=[]
    data={role:[] for role in ROLES}
    duplicates=[]
    for n in ids:
        arrays=loader(n)
        for slot,loc,key in owned(batches[n]):
            if key in seen:
                duplicates.append([n,slot,loc,*key]); continue
            seen.add(key)
            ordering.append(key)
            for role in ROLES: data[role].append(arrays[role][slot,loc])
    bases={}
    details={}
    for role,width in ROLES.items():
        x=np.array(data[role],dtype="float64")
        start=time.perf_counter()
        mu=x.mean(axis=0)
        centered=x-mu
        _,sv,vt=np.linalg.svd(centered,full_matrices=False)
        if len(sv)<4 or sv[3]<=sv[0]*max(centered.shape)*np.finfo(np.float64).eps:
            raise ValueError("Fitting data have numerical rank below four")
        basis=vt[:4].T.copy()
        for col in basis.T:
            if col[np.argmax(abs(col))]<0: col*=-1
        assert np.max(abs(basis.T@basis-np.eye(4)))<TOL
        bases[role]=(mu,basis)
        details[role]=dict(rows=len(x),width=width,top_five_singular_values=sv[:5].tolist(),
                           top_four_energy_fraction=float(sum(sv[:4]**2)/sum(sv**2)),
                           top_four_adjacent_gaps_relative_to_s1=((sv[:4]-sv[1:5])/sv[0]).tolist(),
                           mean_sha256=digest_array(mu),basis_sha256=digest_array(basis),
                           mean_and_basis_bytes=mu.nbytes+basis.nbytes,svd_and_centering_seconds=time.perf_counter()-start)
    return bases,seen,dict(role_fits=details,duplicate_occurrences=duplicates,unique_owned_keys=len(seen),
                          ordered_fit_key_sha256=json_hash(ordering),articles=sorted(d for d in {k[0] for k in seen}))


def graph(batch,fit_keys):
    keys=[(key["document_id"],key["offset"]) for key in batch["keys"]]
    assert len(keys)==len(batch["positions_row0"])==4 and len(set(keys))==4
    w=batch["full_B4"][0]
    assert list(map(tuple,batch["relative_pair_order"]))==list(PAIRS)
    for pos,(doc,offset) in zip(batch["positions_row0"],keys):
        assert doc==w["document_id"] and offset==w["start"]+pos and w["first_owned"]-1<=offset<=w["end"]-2
    overlaps=[[slot,loc,*key] for slot,loc,key in owned(batch) if key in fit_keys]
    keep=[k for k,(i,j) in enumerate(PAIRS) if keys[i] not in fit_keys and keys[j] not in fit_keys]
    return keep,dict(all_B4_overlapping_occurrences=overlaps,
                     excluded_anchor_indexes=[i for i,k in enumerate(keys) if k in fit_keys],
                     excluded_edge_occurrences=[i for i in range(4) if i not in keep],scored_edge_occurrences=keep,
                     held_articles=sorted({w["document_id"] for w in batch["full_B4"]}),
                     fitting_article_overlap=sorted({w["document_id"] for w in batch["full_B4"]}&{k[0] for k in fit_keys}))


def angles(x,mu,V): return (x-mu)@V*math.sqrt(8/x.shape[1])


def trig(raw,model,edges):
    mu,V=model
    left,right=edges.T
    scale=math.sqrt(8/raw.shape[1])
    a=angles(raw,mu,V)
    delta=a[left]-a[right]
    c2=np.cos(delta/2)**2
    value=c2.prod(axis=1)
    jac=np.stack([-.5*np.sin(delta[:,q])*np.prod(c2[:,np.arange(4)!=q],axis=1) for q in range(4)],axis=1)
    def back(weights):
        b=np.zeros(a.shape)
        np.add.at(b,left,weights[:,None]*jac)
        np.add.at(b,right,-weights[:,None]*jac)
        return b@V.T*scale
    dx=raw[left]-raw[right]
    energy=(dx*dx).sum(1)
    proj=np.square(dx@V).sum(1)
    records=dict(scores=value.tolist(),wire_differences=delta.tolist(),raw_pair_energy=energy.tolist(),
                 projected_pair_energy=proj.tolist(),energy_retained=float(proj.sum()/energy.sum()) if energy.sum()>0 else None,
                 principal_wrap_coordinates=int((abs(delta)>math.pi).sum()),coordinates=delta.size,
                 max_abs_wire_angle=float(np.max(abs(delta))),score_min=float(value.min()),score_max=float(value.max()),
                 low_tail=int((value<.01).sum()),high_tail=int((value>.99).sum()))
    return value,back,records


def dense_states(theta):
    # Kronecker RY amplitudes on |0000>, followed by the open ascending CNOT cascade.
    state=torch.ones((len(theta),1),dtype=theta.dtype)
    for q in theta.T:
        col=torch.stack((torch.cos(q/2),torch.sin(q/2)),dim=1)
        state=(state[:,:,None]*col[:,None,:]).flatten(start_dim=1)
    labels=list(range(16))
    for control in range(3):
        target_bit=1<<(2-control)
        control_bit=1<<(3-control)
        permutation=[i^target_bit if i&control_bit else i for i in labels]
        state=state[:,permutation]
    return state


def dense_values(x,model,edges):
    mu,V=(torch.as_tensor(z,dtype=torch.float64) for z in model)
    states=dense_states((x-mu)@V*math.sqrt(8/x.shape[1]))
    i,j=edges.T
    return (states[i]*states[j]).sum(1).square()


def evaluate(raw,models,edges,cot):
    result={}
    signed={}
    refs={}
    start=time.perf_counter()
    for role,x in raw.items():
        refs[role],signed[role],result[role]=trig(x,models[role],edges)
    residual=refs["student"]-refs["teacher"]
    huber=float(sum(residual**2)/len(edges)/2)
    analytic_gradients={"signed_score":signed["student"](cot),"huber":signed["student"](residual/len(edges))}
    trig_seconds=time.perf_counter()-start
    start=time.perf_counter()
    xs=torch.tensor(raw["student"],dtype=torch.float64,requires_grad=True)
    xt=torch.tensor(raw["teacher"],dtype=torch.float64,requires_grad=True)
    vs=dense_values(xs,models["student"],edges)
    vt=dense_values(xt.detach(),models["teacher"],edges)
    err={}
    err["student_value"]=float(np.max(abs(vs.detach().numpy()-refs["student"])))
    err["teacher_value"]=float(np.max(abs(vt.numpy()-refs["teacher"])))
    loss=torch.nn.functional.huber_loss(vs,vt,delta=1.,reduction="mean")
    err["huber_value"]=abs(loss.item()-huber)
    grads={}
    for name,objective in (("signed_score",vs@torch.tensor(cot)),("huber",loss)):
        g,gt=torch.autograd.grad(objective,(xs,xt),retain_graph=True,allow_unused=True)
        assert gt is None
        ag=analytic_gradients[name]
        err[name+"_raw_student_gradient"]=float(abs(ag-g.numpy()).max())
        direction=(np.arange(ag.size).reshape(ag.shape)*37+19)%101-50
        grads[name]=dict(l2=float(np.linalg.norm(ag)),signed_fixed_direction=float(np.sum(ag*direction)/np.linalg.norm(direction)),
                         raw_sha256=digest_array(ag),row_l2=np.linalg.norm(ag,axis=1).tolist())
    return dict(roles=result,student_minus_teacher=residual.tolist(),huber=huber,residual_rms=float(np.sqrt(np.mean(residual**2))),
                raw_gradients=grads,closed_vs_dense_max_abs=err,parity_pass=max(err.values())<=TOL,
                closed_diagnostic_s=trig_seconds,dense_check_s=time.perf_counter()-start)


def cosine(raw,edges):
    i,j=edges.T
    out={}
    for role,x in raw.items():
        norms=np.linalg.norm(x[i],axis=1)*np.linalg.norm(x[j],axis=1)
        if np.any(norms==0): return {"undefined_zero_norm":True}
        out[role]=((x[i]*x[j]).sum(1)/norms).tolist()
    residual=abs(np.array(out["student"])-out["teacher"])
    out["huber"]=float(np.where(residual<=1,residual**2/2,residual-.5).mean())
    return out


def known():
    th=torch.tensor([[math.pi/2,0.,0.,0.]],dtype=torch.float64)
    states=dense_states(th)[0].numpy()
    ideal=np.zeros(16); ideal[[0,15]]=2**-.5
    assert np.max(abs(states-ideal))<TOL
    t=torch.tensor([[.1,-.2,.3,.4],[.9,.2,-.1,-.3]],dtype=torch.float64)
    f=lambda v:float((dense_states(v)[0]@dense_states(v)[1]).square())
    base=f(t); shifted=t.clone(); shifted[1,2]+=2*math.pi
    assert abs(f(shifted)-base)<TOL
    return dict(ghz_amplitude_error=float(np.max(abs(states-ideal))),paired_fidelity=base,after_2pi=f(shifted))


def analyze(batches,loader,output):
    ids=sorted(batches)
    assert len(ids)==6
    fit_ids,held=ids[::2],ids[1::2]
    bases,used,fit_record=fit(batches,loader,fit_ids)
    # Persist role bases before any held archive is opened.
    basis_path=output/"frozen-bases.npz"
    basis_data={role+"_"+k:v for role,(a,b) in bases.items() for k,v in (("mean",a),("basis",b))}
    np.savez(basis_path,**basis_data)
    fit_record["basis_file_sha256"]=sha(basis_path.read_bytes())
    fit_record["basis_file_bytes"]=basis_path.stat().st_size
    comparisons={}
    growth=Counter()
    tails={k:[0,0] for k in ROLES}
    active=0
    parity=True
    nat={k:native(v) for k,v in ROLES.items()}
    for n in held:
        batch=batches[n]
        arrays=loader(n)
        keep,overlap=graph(batch,used)
        if not keep:
            comparisons[n]=dict(identity=overlap,no_eligible_edges=True)
            continue
        pos=batch["positions_row0"]
        rows={k:x[0,pos].astype("float64") for k,x in arrays.items()}
        edges=np.array([PAIRS[k] for k in keep],dtype="int64")
        cot=np.linspace(-.7,.9,4)[keep]
        native_result,pca_result=[evaluate(rows,m,edges,cot) for m in (nat,bases)]
        energy_pass={}
        for k in ROLES:
            a=native_result["roles"][k]["energy_retained"]
            b=pca_result["roles"][k]["energy_retained"]
            energy_pass[k]=a is not None and b is not None and a>0 and b>=2*a
            growth[k]+=energy_pass[k]
            q=pca_result["roles"][k]
            tails[k][0]+=q["low_tail"]+q["high_tail"]
            tails[k][1]+=len(keep)
        response=(pca_result["residual_rms"]>=.02 and pca_result["raw_gradients"]["huber"]["l2"]>=1e-6
                  and all(pca_result["roles"][r]["energy_retained"] is not None for r in ROLES))
        parity=parity and native_result["parity_pass"] and pca_result["parity_pass"]
        active+=response
        comparisons[n]=dict(identity=overlap,energy_pass=energy_pass,response_pass=bool(response),native=native_result,
                            pca=pca_result,full_cosine=cosine(rows,edges))
    checks=dict(energy={k:int(growth[k]) for k in ROLES},response=int(active),near_saturated=tails,parity=parity)
    gate=all(growth[k]>=2 and tails[k][1]>0 and 2*tails[k][0]<=tails[k][1] for k in ROLES) and active>=2 and parity
    return dict(fit_ids=fit_ids,held_ids=held,fitting=fit_record,held=comparisons,gate_components=checks,advance=bool(gate),
                full_parameter_gradient_check_requested=bool(gate),gpu_training_authorized=False,known_answer=known())


def synthetic():
    rng=np.random.default_rng(2913)
    arrays={}
    batches={}
    # Differing hidden widths, conventional ownership and a deliberate shared predictor identity.
    for n in range(1,7):
        row=[]
        for slot in range(4):
            doc=f"wikitext2:train:synthetic{n}_{slot}"
            start=0
            if n==2 and slot==0: doc="wikitext2:train:synthetic1_0"; start=4
            row.append(dict(epoch=0,document_id=doc,start=start,end=start+8,first_owned=start+1))
        w=row[0]
        ps=[0,2,4,6]
        batches[n]=dict(full_B4=row,batch_shape=[4,8],positions_row0=ps,relative_pair_order=PAIRS,
                        keys=[dict(document_id=w["document_id"],offset=w["start"]+p) for p in ps])
        arrays[n]={role:rng.normal(size=(4,8,width)).astype("float32") for role,width in ROLES.items()}
    return batches,lambda n:arrays[n]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path)
    p.add_argument("--archives",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    psutil.Process().cpu_affinity([a.cpu]); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    a.out.mkdir(parents=True,exist_ok=False)
    if a.smoke:
        batches,load=synthetic(); checked={}; metadata={"synthetic":True}
    else:
        if not a.repo or not a.archives: p.error("--repo and --archives are required for the signed probe")
        batches,load,checked,metadata=inputs(a.repo,a.archives)
    outcome=analyze(batches,load,a.out)
    if a.smoke:
        assert len(outcome["held"][2]["identity"]["excluded_edge_occurrences"])==3
        assert outcome["gate_components"]["parity"] and outcome["fitting"]["unique_owned_keys"]==84
    outcome.update(protocol=PROTOCOL,runner_sha256=sha(Path(__file__).read_bytes()),source=metadata,
                   checked_archives=checked,model_forwards=0,optimizer_updates=0,torch_cuda_initialized=torch.cuda.is_initialized(),
                   logical_cpu=a.cpu,numpy_version=np.__version__,torch_version=str(torch.__version__),
                   numpy_blas_thread_limit=1,total_wall_s=time.perf_counter()-start,
                   max_rss_at_finish_bytes=getattr(psutil.Process().memory_info(),"peak_wset",None),
                   finished_utc=datetime.now(timezone.utc).isoformat())
    assert not outcome["torch_cuda_initialized"]
    (a.out/"geometry.json").write_text(json.dumps(outcome,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(dict(gate=outcome["advance"],gate_components=outcome["gate_components"],
                          geometry_sha256=sha((a.out/"geometry.json").read_bytes()),wall_s=outcome["total_wall_s"])))


if __name__=="__main__": main()
