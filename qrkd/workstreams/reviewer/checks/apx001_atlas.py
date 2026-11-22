"""Independent raw-pair atlas audit and full-state Schmidt/finite-difference witness."""
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import os
import sys
for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

FLOOR=1e-8


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(a,b,atol=2e-12):
    assert math.isclose(a,b,rel_tol=1e-10,abs_tol=atol),(a,b)


def quantile(values,p):
    values=sorted(values)
    u=(len(values)-1)*p
    k=int(u)
    return values[k]+(u-k)*(values[min(k+1,len(values)-1)]-values[k])


def validate_raw(root):
    dev,late,selection=[read(root/n) for n in ("development.json","late.json","selection.json")]
    assert dev["selection_sha256"]==late["selection_sha256_before_access"]==sha(root/"selection.json")
    assert selection["input_summary_sha256"]==sha(root/"development-summaries.json")
    assert selection["frozen_at"]<=dev["end"]<late["start"] and dev["pid"]!=late["pid"]
    states=Counter(); rejected=Counter(); valid_rows=defaultdict(list); cells=0
    for stage in (dev,late):
        name=stage["stage"]
        assert stage["status"]=="passed" and stage["summaries_sha256"]==sha(root/(name+"-summaries.json"))
        summaries=read(root/(name+"-summaries.json"))
        lookup={(s["modality"],s["cohort"],s["role"],s["step"],s["mode"],s["bond"]):s for s in summaries}
        for raw in stage["cells"]:
            p=root/raw["name"]; assert sha(p)==raw["sha256"]
            cell=read(p); cells+=1
            assert (cell["cohort"]=="late")== (name=="late")
            for cap,data in cell["caps"].items():
                records=data["rows"]
                assert len(records)==64
                prefix=(cell["modality"],cell["cohort"],cell["role"],cell["step"],cell["mode"],int(cap))
                summary=lookup[prefix]["summary"]
                g=[r for r in records if r["gradient_supported"]]
                assert summary["derivatives"]==len(g) and data["cost"]["vjp_pairs"]==len(g)
                cosines=[]; counters=Counter()
                for r in records:
                    states["all"]+=1
                    close(r["abs_k"],abs(r["k"]-r["exact_k"]))
                    close(r["relative_k"],r["abs_k"]/max(abs(r["exact_k"]),FLOOR))
                    if not r["gradient_supported"]:
                        states["no_grad"]+=1
                        assert "grad_l2" not in r
                        for e in r["endpoint"]:
                            if e["unsupported"]:rejected[e["unsupported"]]+=1
                        continue
                    close(r["relative_grad"],r["grad_l2"]/max(r["norm_exact"],FLOOR))
                    close(r["norm_delta"],r["norm_approx"]-r["norm_exact"])
                    minimum=min(r["norm_approx"],r["norm_exact"])
                    maximum=max(r["norm_approx"],r["norm_exact"])
                    if minimum<=FLOOR:
                        assert r["cosine"] is None
                        cosines.append(1 if maximum<=FLOOR else -1)
                        counters["undefined"]+=1
                    else:
                        expected=(r["norm_exact"]**2+r["exact_dot_error"])/(r["norm_exact"]*r["norm_approx"])
                        close(r["cosine"], max(-1.,min(1.,expected)),atol=1e-6)
                        cosines.append(r["cosine"])
                assert summary["undefined_cosine"]==counters["undefined"]
                if g:
                    close(quantile(cosines,.05),summary["selection_cos_p05"])
                    close(quantile([r["relative_grad"] for r in g],.95),summary["q"]["relative_grad"]["p95"])
                if len(g)!=len(records):
                    assert data["cost"]["extra_guard_checks"]==1
                close(quantile([r["abs_k"] for r in records],.95),summary["q"]["abs_k"]["p95"])
                for t in summary["joint"]:
                    value,grad=t["value_tolerance"],t["gradient_tolerance"]
                    assert t["both_pass"]==sum(r["abs_k"]<=value and r["relative_grad"]<=grad for r in g)
                    assert t["unsupported_with_small_value"]==sum(not r["gradient_supported"] and r["abs_k"]<=value for r in records)
                    assert t["small_value_large_grad"]==sum(r["abs_k"]<=value and r["relative_grad"]>grad for r in g)
                if cell["cohort"]=="validation" and cell["mode"] in ("p1","f2"):
                    flag=(len(g)==64 and quantile([r["abs_k"] for r in records],.95)<=.01
                          and quantile([r["relative_grad"] for r in g],.95)<=.1 and quantile(cosines,.05)>=.95)
                    valid_rows[cell["modality"],cell["mode"],int(cap)].append(flag)
    choices={}
    for domain,reg in selection["selected"].items():
        for mode,obj in reg.items():
            caps=[cap for cap in (1,2) if all(valid_rows[domain,mode,cap])]
            assert len(valid_rows[domain,mode,1])==3 # frozen teacher + two student checkpoints
            assert min(caps)==obj["validated_bond"]
            choices[domain+"_"+mode]=min(caps)
    return {"cells":cells,"pair_bond_rows":states["all"],"unavailable_pair_gradients":states["no_grad"],
            "endpoint_refusals":dict(rejected),"validated_caps":choices,"seal_time":selection["frozen_at"],
            "late_start":late["start"],"selection_sha256":sha(root/"selection.json")}


def angles(row,domain):
    flat=np.asarray(row,dtype=float).ravel()
    if domain=="wikitext":
        # Derive linear weights for each raw coordinate of a 32-bin input map.
        bin_size=len(flat)//32
        groups=(np.arange(len(flat))//bin_size)%4
        coefficient=1/bin_size
    else:
        groups=np.arange(len(flat))%4
        coefficient=1.
    return np.bincount(groups,weights=flat*coefficient,minlength=4),groups,coefficient


def evolved(a,cap):
    gate=np.ones((1,1))
    for angle in a:
        c,s=np.cos(angle/2),np.sin(angle/2)
        gate=np.kron(gate, np.array([[c,-s],[s,c]]))
    v=gate[:,0]
    basis=np.arange(16)
    for q in range(3):
        control=3-q
        v=v[basis ^ (((basis>>control)&1)<<(control-1))]
        if cap is not None:
            # Literal full-state best rank-B projection across this physical cut.
            c=1<<(q+1)
            u,s,h=np.linalg.svd(v.reshape(c,-1),full_matrices=False)
            truncated=(u[:,:cap]*s[:cap])@h[:cap,:]
            v=(truncated/np.linalg.norm(truncated)).ravel()
    return gate@v


def pair(raw_rows,domain,cap):
    a=[angles(z,domain) for z in raw_rows]
    def value(angle_list):
        return (evolved(angle_list[0],cap)@evolved(angle_list[1],cap))**2
    theta=[e[0] for e in a]; original=value(theta); grad=[]
    h=1e-5
    for slot in range(2):
        d=[]
        for wire in range(4):
            plus=[z.copy() for z in theta]; minus=[z.copy() for z in theta]
            plus[slot][wire]+=h;minus[slot][wire]-=h
            d.append((value(plus)-value(minus))/(2*h))
        grad.extend(np.array(d)[a[slot][1]]*a[slot][2])
    return float(original),np.asarray(grad)


def physical(root,banks):
    worst=Counter(); witnesses=[]
    for domain,folder,step in [("mnist","BANK-001-B1-MNIST-20261122",4),
                               ("wikitext","BANK-001-B1-WIKITEXT-20261122-R2",2)]:
        bank=banks/folder
        indices=np.load(bank/"validation.pairs.npy")[:64]
        ts={}; raw={}
        for side,part in (("teacher","teacher"),("student",f"student_{step:03d}")):
            arr=np.load(bank/("validation."+part+".npz"),allow_pickle=False)
            raw[side]=arr["values"]
            tag=0 if side=="teacher" else step
            ts[side]=read(root/"cells"/f"{domain}-validation-{side}-{tag:03d}-f2.json")
            assert arr["keys"][indices].tolist()==ts[side]["endpoint_keys"]
        for i in (0,19,42):
            replay={}
            for side in ("teacher","student"):
                row=ts[side]["caps"]["1"]["rows"][i]
                assert row["ordered_indices"]==indices[i].tolist()
                z=raw[side][indices[i]]
                k,g=pair(z,domain,None); ka,ga=pair(z,domain,1)
                assert row["gradient_supported"]
                for field,val in (("exact_k",k),("k",ka),("grad_l2",np.linalg.norm(ga-g)),
                                  ("norm_exact",np.linalg.norm(g)),("norm_approx",np.linalg.norm(ga))):
                    error=abs(val-row[field])
                    worst[field]=max(worst[field],error)
                    assert error<1e-6,(domain,side,i,field,val,row[field])
                replay[side]=(k,g,ka,ga)
            k,g,ka,ga=replay["student"];t,_,ta,_=replay["teacher"]
            for target,field in [(t,"loss_g_exacttarget"),(ta,"loss_g_approxtarget")]:
                d=np.linalg.norm(np.clip(ka-target,-1,1)*ga-np.clip(k-t,-1,1)*g)
                observed=ts["student"]["caps"]["1"]["rows"][i][field]
                error=abs(d-observed)
                assert error<1e-6,(d,observed)
                worst[field]=max(worst[field],error)
            witnesses.append({"domain":domain,"pair_position":i,"indices":indices[i].tolist(),
                          "exact_k":k,"bond_one_k":ka,"native_gradient_l2_error":float(np.linalg.norm(ga-g))})
    return {"actual_bank_examples":witnesses,"max_absolute_discrepancies":dict(worst)}


if __name__=="__main__":
    root,banks=map(Path,sys.argv[1:3])
    print(json.dumps({"raw":validate_raw(root),"reconstruction":physical(root,banks)},indent=2))
