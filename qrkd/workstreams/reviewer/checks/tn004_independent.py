"""Reconstruct raw timing winners and differentiate fresh circuit fixtures independently."""
import csv
import hashlib
import io
import json
import math
import os
import statistics
import subprocess
import sys
import types
from collections import Counter,defaultdict
from pathlib import Path
os.environ.update({k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")})
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

PRODUCER="36a55f0a85380f2422b95d0c50b96febb9e135cc"
CODE="7259b423bd2e1613751fa7965e1ff0fad2c0a9a0"


def blob(rev,path):
    return subprocess.check_output(["git","show",rev+":"+path])


def timings(folder):
    inventory=json.loads(blob(PRODUCER,"research/evidence/TN-004-B1.json"))
    crosswalk=dict(inventory["files"])
    crosswalk["manifest.json"]=inventory["raw_manifest_fingerprint"]
    for name,expected in crosswalk.items():
        data=(folder/name).read_bytes()
        assert len(data)==expected["bytes"] and hashlib.sha256(data).hexdigest()==expected["sha256"]
    for name,digest in inventory["input_git_blob_bytes_sha256"].items():
        assert hashlib.sha256(blob(CODE,name)).hexdigest()==digest
    timing=json.loads((folder/"timing.json").read_bytes())
    measured=defaultdict(dict)
    hashes=defaultdict(set)
    cal,work,highwater,pids,periods=[],[],[],[],[]
    for pos,entry in enumerate(timing["cells"]):
        data=(folder/entry["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest()==entry["sha256"]
        obj=json.loads(data)
        assert obj["index"]==pos and obj["exit"]==0
        o=obj["observation"]
        n,mode,backend=o["n"],o["mode"],o["method"]
        assert timing["plan"][pos]==[backend,mode,n] and o["affinity"]==[1]
        assert o["metadata"]["bank_rows"]==6 and o["metadata"]["pair_occurrences"]==12
        assert o["metadata"]["dtype"]=="torch.float64" and o["metadata"]["shots"]==0
        assert o["torch_threads"]==o["interop"]==1
        hashes[n].add(tuple(sorted(o["workload_sha256"].items())))
        bands=o["warm"]
        assert len(bands)==5 and all(len(b)==3 for b in bands)
        for t in [o["cold"]]+[t for b in bands for t in b]:
            assert abs(t["forward_s"]+t["backward_s"]-t["combined_s"])<1e-12
        med = {k:statistics.median(statistics.median(t[k] for t in block) for block in bands)
               for k in ("forward_s","backward_s","combined_s")}
        assert med==o["warm_medians"]
        measured[n,mode][backend]=dict(med,cold=o["cold"]["combined_s"])
        assert obj["parent_launch_to_reap_s"]>=o["elapsed_session_s"]>=o["cold"]["combined_s"]
        peaks=[o["memory"][k]["peak_wset"] for k in ("baseline","after_cold_forward","after_cold_reverse","end")]
        assert peaks==sorted(peaks)
        highwater.append((peaks[-1]-peaks[0])/2**20)
        cal.append(o["late_calibration_s"]/o["early_calibration_s"])
        work.append(o["cpu_session_s"]/o["elapsed_session_s"])
        pids.append(o["pid"])
        periods.append((o["start_utc"],o["end_utc"]))
    assert len(measured)==15 and sum(map(len,measured.values()))==39
    assert len(set(zip(pids,periods)))==39 and all(a[1]<b[0] for a,b in zip(periods,periods[1:]))
    assert all(len(v)==1 for v in hashes.values())
    published=list(csv.DictReader(io.StringIO(blob(PRODUCER,"workstreams/tensor_networks/tn004/winners.csv").decode())))
    winners,near,cold,wide={},{},Counter(),{}
    for row in published:
        n,mode=int(row["n"]),row["mode"]
        methods=measured[n,mode]
        winner=lambda key:min(methods,key=lambda m:methods[m][key])
        warm=winner("combined_s")
        assert warm==row["warm_winner"] and winner("forward_s")==row["forward_winner"]
        assert winner("backward_s")==row["reverse_winner"] and winner("cold")==row["cold_winner"]
        peers={m for m in methods if m!=warm and methods[m]["combined_s"]/methods[warm]["combined_s"]<=1.10}
        assert peers==set(row["within_10_percent"].split())
        label=mode+"_"+str(n)
        winners[label]=warm
        if peers:
            near[label]=sorted(peers)
        cold[winner("cold")]+=1
        if n==64:
            wide[mode]=methods["mps"]["combined_s"]/methods["analytic"]["combined_s"]
    return {"files":len(crosswalk),"timed_cells":len(pids),"unique_pids":len(set(pids)),
            "warm_calls":15*len(pids),"tie_alternatives":near,"warm_winners":winners,
            "n64_mps_to_analytic_ratio":wide,"cold_winner_counts":dict(cold),
            "calibration_late_over_early_range":[min(cal),max(cal)],
            "median_worker_cpu_to_wall":statistics.median(work),"peak_wset_delta_mib_range":[min(highwater),max(highwater)]}


def module_at_commit():
    pkg=types.ModuleType("audit_analytic")
    pkg.__path__=[]
    sys.modules[pkg.__name__]=pkg
    for name in ("numerics","dense","mps","analytic"):
        mod=types.ModuleType("audit_analytic."+name)
        mod.__package__=pkg.__name__
        sys.modules[mod.__name__]=mod
        setattr(pkg,name,mod)
        exec(compile(blob(CODE,"src/qrkd/"+name+".py"),name+".py","exec"),mod.__dict__)
    return mod


def explicit(x,n,reps):
    # Construct a tensor product of full 2x2 rotations. Scramble basis indices
    # by simulating classical bits under each chronological CNOT.
    gate=np.ones((1,1),dtype=x.dtype)
    for q in range(n):
        angle=sum(x[q::n])/2
        c,s=np.cos(angle),np.sin(angle)
        gate=np.kron(gate,np.array([[c,-s],[s,c]]))
    perm=[]
    for label in range(2**n):
        bits=list(map(int,format(label,f"0{n}b")))
        for q in range(n-1):
            bits[q+1]^=bits[q]
        perm.append(int("".join(map(str,bits)),2))
    a=np.zeros(2**n,dtype=x.dtype)
    a[0]=1
    for _ in range(reps):
        v=gate@a
        a[perm]=v
    return a


def algebra():
    mod=module_at_commit()
    rng=np.random.default_rng(71197)
    pairs=[(0,2),(1,1),(2,0),(4,1),(4,1),(0,0)]
    c=np.array([-.72,.19,.37,.58,-.11,-.3])
    ix=torch.tensor(pairs,dtype=torch.long)
    errors=[]
    for n in (1,3,5,6):
        raw=rng.normal(0,.8,(5,3*n))
        for r,m in ((1,"fidelity"),(2,"fidelity"),(1,"first_wire_hs")):
            def read(states):
                if m=="fidelity":
                    return np.array([(states[i]@states[j])**2 for i,j in pairs])
                rho=[v.reshape(2,-1)@v.reshape(2,-1).T for v in states]
                return np.array([np.trace(rho[i]@rho[j]) for i,j in pairs])
            states=[explicit(x,n,r) for x in raw]
            expected=read(states)
            expected_grad=np.zeros_like(raw)
            for i in [0,1,2,4]:
                for j in range(raw.shape[1]):
                    marked=raw[i].astype(complex)
                    marked[j]+=1e-25j
                    changed=states.copy()
                    changed[i]=explicit(marked,n,r)
                    expected_grad[i,j]=c@read(changed).imag/1e-25
            bank=torch.tensor(raw,requires_grad=True)
            spec=mod.KernelSpec(n,r,m)
            actual=mod.pair_values(bank,ix,spec).values
            ct=torch.tensor(c)
            (grad,)=torch.autograd.grad(actual@ct,bank)
            api=mod.input_vjp(bank,ix,ct,spec)
            assert torch.equal(grad,api) and torch.count_nonzero(grad[3])==0
            e=float(np.max(abs(actual.detach().numpy()-expected)))
            g=float(np.max(abs(grad.numpy()-expected_grad)))
            assert e<2e-13 and g<2e-13
            errors.append((e,g,raw.size))
    # With only the last wire active and no CNOT leaving it, R2 is a
    # twofold local rotation regardless of the other 64 physical wires.
    n=65
    a,b=.13,.91
    bank=torch.zeros(2,n,dtype=torch.float64)
    bank[0,-1]=a
    bank[1,-1]=b
    spec=mod.KernelSpec(n,2,"fidelity")
    ix=torch.tensor([[0,1]],dtype=torch.long)
    actual=mod.pair_values(bank,ix,spec).values.item()
    grad=mod.input_vjp(bank,ix,torch.ones(1,dtype=torch.float64),spec)
    assert abs(actual-math.cos(a-b)**2)<5e-14
    assert abs(grad[0,-1].item()+math.sin(2*(a-b)))<5e-14
    assert abs(grad[1,-1].item()-math.sin(2*(a-b)))<5e-14
    # Compare near-antipodal first-wire probability with an independent product
    # of exact represented binary64 angles evaluated at 80 decimal places.
    import mpmath as mp
    mp.mp.dps=80
    near=torch.zeros(2,4,dtype=torch.float64)
    near[1,0]=math.pi
    v=mod.pair_values(near,ix,mod.KernelSpec(4,1,"first_wire_hs")).values.item()
    reference=float(mp.cos(mp.mpf(float(near[1,0]))/2)**2)
    assert reference>0 and abs(v/reference-1)<1e-13
    return {"ordinary_cases":len(errors),"max_value_error":max(v[0] for v in errors),
            "max_vjp_error":max(v[1] for v in errors),"vjp_coordinates":sum(v[2] for v in errors),
            "65_wire_r2_value":actual,"65_wire_r2_endpoint_gradient":grad[0,-1].item(),
            "antipodal_projected_binary64":v,"antipodal_projected_high_precision":reference}


if __name__=="__main__":
    print(json.dumps({"raw":timings(Path(sys.argv[1])),"analytic":algebra()},indent=2,sort_keys=True))
