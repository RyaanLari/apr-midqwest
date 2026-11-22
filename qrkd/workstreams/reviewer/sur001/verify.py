"""Check SUR-001 validation decisions, amortization and native YZ3 Nyström gradients."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import numpy as np
import torch

ROOT="f4e6fa650f77a7670c8692a2dd258c445246bcd2"
LOCK="0af231cd5bf37f633fdeb18a77ff482160f4ce78"
FIT="33b2014bce1cb1077601b94f8dcd89fcb9927c2b"


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def scores(record):
    terms=[]
    for role in ("student","teacher"):
        r=record[role]
        terms.extend([r["value_rmse"]/.02,r["raw_gradient"]["relative"]/.1,(1-r["raw_gradient"]["cosine"])/.05])
    u=record["update"]["both"]
    return max(*terms,u["relative"]/.1,(1-u["cosine"])/.05)


def state(x):
    _,c,h,w=x.shape
    tiles=[x[:,:,i*h//2:(i+1)*h//2,j*w//2:(j+1)*w//2].flatten(1) for i in range(2) for j in range(2)]
    u=torch.stack([v.mean(1) for v in tiles]+[(v.square().mean(1)+1e-8).sqrt() for v in tiles],dim=1)
    th=torch.pi/2*torch.tanh(u/(1+u.square().mean(1,keepdim=True)).sqrt())
    return circuit(th)


def circuit(th):
    a,b=th.chunk(2,1)
    basis=torch.arange(16)
    bits=((basis[:,None]>>torch.arange(4))&1).bool()
    c,s=torch.cos(a/2),torch.sin(a/2)
    z=torch.exp(-.5j*b)
    block=torch.ones((len(th),16,16),dtype=torch.complex128)
    for i in range(4):
        out,inp=bits[:,None,i],bits[None,:,i]
        y=torch.where(out==inp,c[:,i,None,None],torch.where(out,s[:,i,None,None],-s[:,i,None,None]))
        block=block*y*torch.where(out,z[:,i,None,None].conj(),z[:,i,None,None])
    v=block[:,:,0]
    for _ in range(2):
        for i in range(3):
            v=v[:,basis^(((basis>>i)&1)<<(i+1))]
        v=(block*v[:,None,:]).sum(-1)
    return v


def vectors(bank,phase,step,role,keys):
    tag="teacher" if role=="teacher" else f"student_{step:03d}"
    with np.load(bank/(phase+"."+tag+".npz")) as data:
        index={k:i for i,k in enumerate(data["keys"].tolist())}
        return torch.tensor(data["values"][[index[k] for k in keys]],dtype=torch.float64)


def approximate(x,lm):
    cross=(state(x)@lm[0].conj().T).abs().square()
    return cross@lm[1]


def native(bank, folder, cell, stage, eval_step):
    pairs=torch.tensor(cell["pairs"],dtype=torch.long)
    values={}
    measured={}
    for role in ("teacher","student"):
        receipt=read(folder/"fit"/("mnist-EXT-YZ3-F-v1-"+role)/"receipt.json")["stages"]
        names=receipt["base"]["new_landmarks"]+(receipt["refresh"]["new_landmarks"] if stage=="refresh" else [])
        v=state(vectors(bank,"fit",0,role,names)).detach()
        gram=(v@v.conj().T).abs().square()
        eig,ev=torch.linalg.eigh(gram)
        keep=eig>1e-8
        lm=(v,ev[:,keep]*eig[keep].rsqrt())
        raw=vectors(bank,"late",eval_step,role,cell["keys"])
        x,y=[raw[pairs[:,i]].detach().requires_grad_() for i in (0,1)]
        ex=(state(x).conj()*state(y)).sum(1).abs().square()
        ap=(approximate(x,lm)*approximate(y,lm)).sum(1)
        def slopes(k):
            dx,dy=torch.autograd.grad(k.sum(),(x,y))
            return torch.stack((dx.flatten(1),dy.flatten(1)),dim=1)
        g,e=slopes(ap),slopes(ex)
        ref=cell["records"]["NY-"+stage][role]
        rel=(g-e).norm()/e.norm()
        cos=(g*e).sum()/(g.norm()*e.norm())
        rmse=(ap-ex).square().mean().sqrt()
        recorded=[ref["value_rmse"],ref["raw_gradient"]["relative"],ref["raw_gradient"]["cosine"]]
        actual=[float(rmse.detach()),float(rel),float(cos)]
        assert max(abs(x-y) for x,y in zip(actual,recorded))<4e-5,(role,actual,recorded)
        # An actual finite difference uses only values from the independent native-input implementation.
        d=torch.randn(raw.shape,dtype=torch.float64,generator=torch.Generator().manual_seed(88331))
        d/=d.norm()
        def loss(z):
            a=approximate(z,lm)
            return (a[pairs[:,0]]*a[pairs[:,1]]).sum()
        fd=float((loss(raw+1e-4*d)-loss(raw-1e-4*d))/2e-4)
        ad=float((g[:,0]*d[pairs[:,0]].flatten(1)).sum()+(g[:,1]*d[pairs[:,1]].flatten(1)).sum())
        assert abs(fd-ad)<2e-7,(fd,ad)
        measured[role]=dict(raw_derivative_relative=float(rel),kernel_rmse=actual[0],rank=int(keep.sum()),fd=fd,ad=ad,fd_error=abs(fd-ad))
        values[role]=(ex.detach(),ap.detach(),e,g)
    te,ta,_,_=values["teacher"]
    se,sa,ge,ga=values["student"]
    def update(p,ts,gr):
        d=torch.zeros(len(cell["keys"]),gr.shape[-1],dtype=torch.float64)
        force=gr*(p-ts).clamp(-1,1)[:,None,None]/len(pairs)
        for j in (0,1):
            d.index_add_(0,pairs[:,j],force[:,j])
        return d
    true=update(se,te,ge)
    for k,p,t,g in (("both",sa,ta,ga),("approx_teacher_only",se,ta,ge),("approx_student_only",sa,te,ga)):
        rel=float((update(p,t,g)-true).norm()/true.norm())
        assert abs(rel-cell["records"]["NY-"+stage]["update"][k]["relative"])<4e-5
        measured[k]=rel
    return measured


def equal(a,b):
    assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(a,b)


def main(store):
    torch.set_num_threads(1)
    folder=store/"SUR-001-D1-20261122"
    manifest=read(folder/"manifest.json")
    for n,h in manifest["files"].items():
        p=folder/n
        assert digest(p)==h["sha256"] and p.stat().st_size==h["bytes"]
    decision=read(folder/"decision.json")
    assert digest(folder/"decision.json")==subprocess.check_output(["git","show",LOCK+":workstreams/quantum_extensions/sur001/decision.sha256"],text=True).strip()
    assert read(folder/"late-access.json")["decision_sha256"]==digest(folder/"decision.json")
    for a,b in ((FIT,LOCK),(LOCK,ROOT)):
        subprocess.run(["git","merge-base","--is-ancestor",a,b],check=True)
    all_files={}
    recs={}
    counts=Counter()
    selected={}
    cross_terms=set()
    front=read(folder/"frontier.json")
    base_banks={"mnist":store/"BANK-001-B1-MNIST-20261122","wiki":store/"BANK-001-B1-WIKITEXT-20261122-R2"}
    for name,bank in base_banks.items():
        bankgroups={}
        keys={}
        for phase in ("fit","validation","late"):
            rr=read(bank/(phase+".rows.json"))
            bankgroups[phase]={r["group_id"] for r in rr}
            keys[phase]={r["key"] for r in rr}
        assert (bankgroups["fit"] & bankgroups["validation"] | bankgroups["fit"] & bankgroups["late"] | bankgroups["validation"] & bankgroups["late"])==set()
        for target in ("S01-F1","EXT-YZ3-F-v1"):
            family=name+"/"+target
            role_receipts={}
            for role in ("student","teacher"):
                r=read(folder/"fit"/(name+"-"+target+"-"+role)/"receipt.json")
                role_receipts[role]=r
                assert r["step"]==0 and r["code_commit"]==FIT and not r["dirty"]
                bins=[]
                fitrows=read(bank/"fit.rows.json")
                keyed={row["key"]:row["group_id"] for row in fitrows}
                for stage in ("base","refresh"):
                    sr=r["stages"][stage]
                    chosen=set(sr["new_row_ids"]);assert chosen<=keys["fit"] and set(sr["new_landmarks"])<=chosen and len(sr["new_landmarks"])==8
                    bins.append({keyed[k] for k in chosen})
                    pp=sr["pair_ids"];assert len({tuple(sorted(pair)) for pair in pp})==len(pp)==128
                    assert all(fitrows[i]["key"] in chosen for pair in pp for i in pair)
                    counts["scalar_fit"]+=len(pp);counts["pair_vjp_fit"]+=len(pp)
                    ny=sr["methods"]["NY"]; dim=8 if stage=="base" else 16
                    counts["landmark_scalar_fit"]+=dim**2
                    assert ny["oracle_pair_values"]==dim**2
                assert not bins[0]&bins[1]
            val=[]
            for phase in ("fit","validation","late"):
                for p in sorted((folder/phase).glob(name+"-"+target+"-*.json")):
                    c=read(p)
                    assert c["cohort"]==phase and set(c["keys"])<=keys[phase] and len(c["pairs"])==64
                    assert c["code_commit"]==(LOCK if phase=="late" else FIT) and not c["dirty"] and not c["source_label_access"]
                    bank_keys=[r["key"] for r in read(bank/(phase+".rows.json"))]
                    raw_pairs=(role_receipts["student"]["stages"]["base"]["pair_ids"] if phase=="fit" else np.load(bank/(phase+".pairs.npy")))[:64]
                    assert [(c["keys"][i],c["keys"][j]) for i,j in c["pairs"]]==[(bank_keys[i],bank_keys[j]) for i,j in raw_pairs]
                    counts["cells_"+phase]+=1
                    if phase=="validation":
                        val.append(c)
                        all_files[p.relative_to(folder).as_posix()]=digest(p)
                    if phase=="late" and name=="mnist" and target=="EXT-YZ3-F-v1":
                        recs[c["step"]]=c
            assert len(val)==2
            worst={}
            for uid in val[0]["records"]:
                if uid.split("-")[0] in ("DIRECT","STRUCT","ZERO"):
                    continue
                worst[uid]=max(scores(v["records"][uid]) for v in val)
            passing=sorted((k for k,v in worst.items() if v<=1),key=lambda k:(worst[k],k))
            assert passing==decision["results"][family]["all_passing"]
            selected[family]=passing[0] if passing else None
            assert selected[family]==decision["results"][family]["chosen"]
            late_val=max(val,key=lambda x:x["step"])
            data=late_val["records"]
            global_setup=sum(c["wall_seconds"] for c in val)+sum(c["fit_wall_seconds"] for c in role_receipts.values())
            for uid_route,table in front[family].items():
                uid,route,mode=uid_route.split("/")
                row=data[uid]
                stages=("base","refresh") if uid.endswith("-refresh") else ("base",)
                roles={"both":("student","teacher"),"teacher_only":("teacher",),"student_only":("student",)}[route]
                fit=sum(role_receipts[k]["stages"][s]["methods"][row["kind"]]["standalone_new_cost_s"] for k in roles for s in stages)
                equal(fit,table["cold_candidate_fit_s"]);equal(global_setup,table["cold_search_s"])
                hit=statistics.median(statistics.median(r["timing"]["cache_lookup"]["warm_samples_s"]) for r in data.values())
                opt={}
                for role,field in (("teacher","teacher_materialize"),("student","live_student_vjp")):
                    baseline=min((data["DIRECT-base"],data["STRUCT-base"]),key=lambda r:statistics.median(r["timing"][field]["warm_samples_s"]))
                    opt[role]=baseline
                def costs(teacher,student):
                    a,b=teacher["timing"]["teacher_materialize"],student["timing"]["live_student_vjp"]
                    initial=a["cold_s"]+b["cold_s"]+teacher["load_role_seconds"]["teacher"]+student["load_role_seconds"]["student"]+(hit if mode=="cached" else 0)
                    steady=statistics.median(b["warm_samples_s"])+(hit if mode=="cached" else statistics.median(a["warm_samples_s"]))
                    return initial,steady
                e0,em=costs(opt["teacher"],opt["student"])
                a0,am=costs(row if "teacher" in roles else opt["teacher"],row if "student" in roles else opt["student"])
                equal(em,table["marginal_exact_s"]);equal(am,table["marginal_candidate_s"])
                for n,rowcost in table["costs"].items():
                    n=int(n)
                    equal(e0+(n-1)*em,rowcost["exact_s"])
                    equal(fit+a0+(n-1)*am,rowcost["candidate_fit_only_s"])
                    equal(global_setup+a0+(n-1)*am,rowcost["candidate_full_search_s"])
                for key,fixed in (("break_even_fit_uses",fit),("break_even_full_search_uses",global_setup)):
                    start=fixed+a0-e0
                    n=table[key]
                    if n is None:
                        assert am>=em
                        if start<=0:
                            assert am>em
                            counts["initial_only_cost_leads"]+=1
                    else:
                        assert start+(n-1)*(am-em)<=1e-10 and (n==1 or start+(n-2)*(am-em)>-1e-10)
                if row["kind"]=="NY":
                    scalar=late_val["unique_rows"]*(16 if row["stage"]=="refresh" else 8)
                    assert row["timing"]["live_query_counts_per_call"]["student_cross_or_pair_vjp_terms"]==scalar
                    if family=="mnist/EXT-YZ3-F-v1" and scalar==1968:
                        cross_terms.add(scalar)
                counts["frontiers"]+=1
    assert all_files==decision["inputs"] and selected["mnist/EXT-YZ3-F-v1"]=="NY-refresh" and sum(bool(v) for v in selected.values())==1
    for my,other in (("scalar_fit","fit_label_values"),("pair_vjp_fit","fit_label_pair_vjps"),("landmark_scalar_fit","fit_landmark_pair_values")):
        assert counts[my]==manifest["oracle_ledger"][other]
    vals={str(s):native(base_banks["mnist"],folder,c,"refresh",s) for s,c in recs.items()}
    vals["8_base"]=native(base_banks["mnist"],folder,recs[8],"base",8)
    acc=front["mnist/EXT-YZ3-F-v1"]["NY-refresh/both/cached"]
    cheap=front["mnist/EXT-YZ3-F-v1"]["MLP-VG-base/both/fresh"]
    return {"payloads":len(manifest["files"]),"counts":dict(counts),"selected":selected,"stable_selection_sha256":digest(folder/"decision.json"),
            "independent_late":vals,"selected_live_cross_terms":sorted(cross_terms),"selected_marginal_exact_candidate_s":[acc["marginal_exact_s"],acc["marginal_candidate_s"]],
            "selected_fit_only_break_even":acc["break_even_fit_uses"],"unqualified_mlp_fit_search_break_even":[cheap["break_even_fit_uses"],cheap["break_even_full_search_uses"]]}


if __name__=="__main__":
    print(json.dumps(main(Path(sys.argv[1])),indent=2))
