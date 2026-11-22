"""Single-thread, cache-only W2-YCZ-R1-PRE verification and measured comparison."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""

import numpy as np
import psutil
import torch

from circuit import (EPSILON,SCALE,dense_fidelity,normalized_bins,original_fidelity,
                     overlap_by_parity,paired_fidelity,relation,split_bins)

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"workstreams/classical_baselines/language_local_observable"))
from run import BATCHES, FIELD, FIELD_HASH, FIELD_PATH, EDGES, NATIVE, data, midranks, spearman

FREEZE="811be4686029e92d73c7f35a03219836782f9b91"
SIGNED=(.3,-.4,.8,-.6)
SCORE_TOL=1e-10
WEIGHTED_TOL=1e-10
SIGNED_TOL=1e-9


def sha(data):
    return sha256(data).hexdigest()


def dt():
    return datetime.now(timezone.utc).isoformat()


def dump(path,payload):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(payload,indent=2,allow_nan=False)+"\n")


def maxerr(a,b):
    return float((a.detach()-b.detach()).abs().max())


def array(a):
    return a.detach().contiguous().numpy()


def alignment(a,b):
    v,w=a.double().reshape(-1),b.double().reshape(-1)
    n=float(v.norm());m=float(w.norm())
    c=None if not n*m else max(-1.,min(1.,float(v@w)/(n*m)))
    return dict(candidate_norm=n,original_norm=m,cosine=c,one_minus_cosine=None if c is None else 1-c)


def structural():
    z=torch.eye(32,dtype=torch.float64)
    a,b=split_bins(z)
    exact_z=torch.zeros_like(a)
    for i in range(32):
        q=i%4
        exact_z[i,q]=1
        row_a,row_b=(exact_z[i],torch.zeros(4,dtype=z.dtype)) if i%8<4 else (torch.zeros(4,dtype=z.dtype),exact_z[i])
        assert torch.equal(a[i],row_a) and torch.equal(b[i],row_b)
    assert torch.equal(a+b,exact_z)
    assert SCALE==1.
    theta=torch.tensor([[math.pi/2,0,0,0],[math.pi/2,0,0,0]],dtype=z.dtype)
    phase=torch.tensor([[0.,0,0,0],[0.,0,0,math.pi]],dtype=z.dtype)
    pair=torch.tensor([[0,1]])
    def one(x,y,entangled):
        overlap=overlap_by_parity(x,y,pair,entangled=entangled)
        return float(overlap.abs().square()[0])
    action=one(theta,phase,True)
    off=one(theta,phase,False)
    assert action<=1e-15 and abs(off-1)<=1e-15
    assert abs(one(theta,phase[:1].expand_as(phase),True)-1)<=1e-15
    assert abs(one(torch.zeros_like(theta),phase,True)-1)<=1e-15
    # Same original merged sums with distinct phase/amplitude allocations.
    a_diff=torch.tensor([[0.,0,0,0],[.7,0,0,0]],dtype=z.dtype)
    b_diff=-a_diff
    assert torch.equal(a_diff+b_diff,torch.zeros_like(a_diff))
    distinct=one(a_diff,b_diff,True)
    assert math.isclose(distinct,math.cos(.35)**2,abs_tol=1e-15)
    return dict(scanned_unit_pooled_impulses=32,scale=SCALE,no_phase_or_identical_phase_chain_cancels=True,
                phase_alone_global_state_unchanged=True,ghz_pair_with_chain=action,ghz_pair_without_chain=off,
                equal_merged_angle_pair_kernel=distinct,equal_merged_angle_original=1.)


def job_vjps(student,teacher,kernel,check_duplicate=False):
    s=student.clone().requires_grad_(True)
    t=teacher.clone().requires_grad_(True)
    pairs=torch.tensor(NATIVE,dtype=torch.long)
    loss,sv,tv=relation(s,t,pairs,kernel)
    g,gt=torch.autograd.grad(loss,(s,t),allow_unused=True,retain_graph=True)
    seed=torch.tensor(SIGNED,dtype=s.dtype)
    gv=torch.autograd.grad(sv@seed,s,retain_graph=True)[0]
    assert gt is None and not tv.requires_grad and sv.requires_grad
    assert bool(torch.isfinite(g).all() and torch.isfinite(gv).all())
    assert sv[0].item()==sv[2].item() and tv[0].item()==tv[2].item()
    d=None
    if check_duplicate:
        unique=torch.tensor((NATIVE[0],NATIVE[1],NATIVE[3]))
        seed=torch.tensor((SIGNED[0]+SIGNED[2],SIGNED[1],SIGNED[3]),dtype=s.dtype)
        combined=torch.autograd.grad(kernel(s,unique)@seed,s)[0]
        d=maxerr(gv,combined)
    return (sv,tv,loss,g,gv),d


def parity(student,teacher):
    ref,_=job_vjps(student,teacher,dense_fidelity)
    val,duplicate=job_vjps(student,teacher,paired_fidelity,check_duplicate=True)
    original,_=job_vjps(student,teacher,original_fidelity)
    es,et,eloss,eg,ev=[maxerr(a,b) for a,b in zip(val,ref,strict=True)]
    if student.dtype==torch.float64:
        assert max(es,et)<=SCORE_TOL and eg<=WEIGHTED_TOL and max(ev,duplicate)<=SIGNED_TOL
    report=dict(max_score_abs=max(es,et),weighted_loss_abs=eloss,weighted_raw_hidden_vjp_max_abs=eg,
                signed_raw_hidden_vjp_max_abs=ev,duplicate_combined_signed_vjp_max_abs=duplicate,
                student_ordered_candidate_scores=val[0].detach().tolist(),teacher_ordered_candidate_scores=val[1].detach().tolist(),
                student_ordered_original_scores=original[0].detach().tolist(),teacher_ordered_original_scores=original[1].detach().tolist(),
                weighted_candidate_loss=float(val[2].detach()),weighted_original_loss=float(original[2].detach()),
                live_weighted_adjoint_alignment=alignment(val[3],original[3]),detached_teacher=True,
                candidate_gradient_raw_coordinates=val[3].numel(),
                candidate_nonzero_gradient_coordinates=int(val[3].count_nonzero().item()))
    return report,val,original


def directional_fds(s,t):
    s=s.double().clone().requires_grad_(True); t=t.double()
    pairs=torch.tensor(NATIVE,dtype=torch.long)
    analytic=torch.autograd.grad(relation(s,t,pairs)[0],s)[0]
    rng=torch.Generator(device="cpu").manual_seed(104729)
    vectors=[torch.randn(s.shape,generator=rng,dtype=s.dtype) for j in range(3)]
    vectors=[x/x.norm() for x in vectors]
    for i,j in ((0,2),(1,109),(3,381)):
        v=torch.zeros_like(s);v[i,j]=1
        vectors.append(v)
    report=[]
    with torch.no_grad():
        for d in vectors:
            h=1e-5
            a=relation(s+h*d,t,pairs,dense_fidelity)[0]
            b=relation(s-h*d,t,pairs,dense_fidelity)[0]
            fd=float((a-b)/(2*h))
            vjp=float((analytic*d).sum())
            assert math.isclose(fd,vjp,abs_tol=1e-10,rel_tol=3e-5)
            report.append(dict(dense_central_fd=fd,transfer_vjp=vjp,abs_error=abs(fd-vjp)))
    return report


def epsilon_checks():
    generator=torch.Generator(device="cpu").manual_seed(90210)
    s=torch.randn((4,384),dtype=torch.float64,generator=generator)
    t=torch.randn((4,768),dtype=torch.float64,generator=generator)
    edges=torch.tensor(NATIVE)
    d=torch.zeros_like(s)
    d[0,:12]=.51;d[0,48:60]=.37;d[0,72:84]=-.11
    out={}
    for name,scale in (("zero",0.),("below",.3),("above",1.3)):
        raw=s.clone()
        raw[0].zero_()
        raw[0,:12]=scale*EPSILON
        raw.requires_grad_(True)
        tracked=relation(raw,t,edges)[0]
        g=torch.autograd.grad(tracked,raw)[0]
        independent=relation(raw,t,edges,dense_fidelity)[0]
        rg=torch.autograd.grad(independent,raw)[0]
        co=float((g*d).sum()*EPSILON)
        h=1e-5
        with torch.no_grad():
            fd=float((relation(raw+h*EPSILON*d,t,edges,dense_fidelity)[0]-
                      relation(raw-h*EPSILON*d,t,edges,dense_fidelity)[0])/(2*h))
        error=maxerr(g*EPSILON,rg*EPSILON)
        assert error<=WEIGHTED_TOL and math.isclose(co,fd,abs_tol=1e-10,rel_tol=3e-5)
        out[name]=dict(epsilon_scaled_autograd=co,epsilon_scaled_dense_fd=fd,scaled_all_coordinates_max_abs=error)
    # Check exact equal forward directions without declaring the epsilon kink smooth.
    q=torch.zeros((1,384),dtype=s.dtype);q[0,:12]=EPSILON
    q.requires_grad_(True)
    value=split_bins(normalized_bins(q))[0][0,0]
    slope=float((torch.autograd.grad(value,q)[0]*q.detach()).sum())
    assert abs(slope)<1e-10
    return dict(near_clamp=out,exact_clamp_radial_derivative_selected=slope)


def reconstruct(windows):
    unique=torch.tensor(EDGES,dtype=torch.long)
    with_cal=[]
    raw_archive={}
    old_raw=subprocess.check_output(["git","-C",str(ROOT),"show",f"{FIELD}:{FIELD_PATH}"])
    assert sha(old_raw)==FIELD_HASH
    historical=json.loads(old_raw)
    prior={r["batch_index"]:r for r in historical["rank_statistics"]["all_unique_edges"]["correlations"]}
    for n,s,t,identity,js,parent in windows:
        sd,td=s.double(),t.double()
        p64,exact,base=parity(sd,td)
        p32,_,_=parity(s,t)
        assert p64["candidate_gradient_raw_coordinates"]==4*384
        value={}
        dis={}
        reconstruction={}
        for role,h in (("student",sd),("teacher",td)):
            with torch.no_grad():
                z=normalized_bins(h)
                a,b=split_bins(z)
                old=z.reshape(4,8,4).sum(dim=-2)
                err=maxerr(a+b,old)
                assert err<=1e-12
                reconstruction[role]=dict(a=a.tolist(),b=b.tolist(),max_abs_a_plus_b_vs_native=err)
                candidate=paired_fidelity(h,unique)
                no=paired_fidelity(h,unique,entangled=False)
                original=original_fidelity(h,unique)
                assert maxerr(candidate,dense_fidelity(h,unique))<=SCORE_TOL
                assert maxerr(no,dense_fidelity(h,unique,entangled=False))<=SCORE_TOL
                diff=(candidate-no).abs()
            value[role]=dict(candidate=candidate.tolist(),no_cnot=no.tolist(),original=original.tolist())
            dis[role]=dict(max_abs=maxerr(candidate,no),count_beyond_dense_tolerance=int((diff>SCORE_TOL).count_nonzero().item()))
        tval=value["teacher"]
        sat={k:midranks([1.-x for x in v]) for k,v in tval.items()}
        jr=midranks(js)
        align={k:spearman(v,jr) for k,v in sat.items()}
        expected=prior[n]["rank_spearman"]
        assert math.isclose(align["original"],parent,rel_tol=0,abs_tol=1e-12)
        assert sat["original"].tolist()==prior[n]["rank_vectors"]["row_l2_r1"]
        align["hidden_cosine_context"]=expected["hidden_cosine"]
        p=dict(batch_index=n,identity=identity,teacher_js_nats=js,fp64_full_pair_values=value,midranks={
               **{k:v.tolist() for k,v in sat.items()},"teacher_js":jr.tolist()},predictive_spearman=align,
               entangler_differences=dis,reconstructed_wire_angles=reconstruction,fp64=p64,fp32=p32)
        raw_archive[f"batch{n:03d}-candidate-weighted-vjp"]=array(exact[3])
        raw_archive[f"batch{n:03d}-original-weighted-vjp"]=array(base[3])
        raw_archive[f"batch{n:03d}-candidate-signed-vjp"]=array(exact[4])
        with_cal.append(p)
    return with_cal,raw_archive


def eligibility(rows):
    assert tuple(a["batch_index"] for a in rows)==BATCHES
    items={m:[r["predictive_spearman"][m] for r in rows] for m in ("candidate","original","no_cnot","hidden_cosine_context")}
    if any(x is None or not math.isfinite(x) for v in items.values() for x in v):
        return dict(eligible=False,failure="undefined predictive metric")
    n={m:statistics.mean(v) for m,v in items.items()}
    signed=[r["fp64"]["live_weighted_adjoint_alignment"]["one_minus_cosine"] for r in rows]
    have_signed=all(x is not None and math.isfinite(x) for x in signed)
    median=statistics.median(signed) if have_signed else None
    wins=sum(a>b for a,b in zip(items["candidate"],items["original"],strict=True))
    verified_gradient=all(math.isfinite(z) and z>0 for row in rows for dtype in ("fp64","fp32")
        for z in [row[dtype]["live_weighted_adjoint_alignment"]["candidate_norm"],row[dtype]["live_weighted_adjoint_alignment"]["original_norm"]])
    noncancelling={role:sum(r["entangler_differences"][role]["count_beyond_dense_tolerance"] for r in rows)
                   for role in ("student","teacher")}
    checks=dict(mean_candidate_gain_at_least_005=n["candidate"]>=n["original"]+.05,
                strictly_better_windows_at_least_four=wins>=4,
                candidate_at_least_no_cnot=n["candidate"]>=n["no_cnot"],
                median_gradient_1_minus_cosine_at_least_010=median is not None and median>=.10,
                live_finite_positive_raw_gradients=verified_gradient,entangler_real_pairs_both_roles=all(v>0 for v in noncancelling.values()))
    return dict(eligible=all(checks.values()),checks=checks,mean_spearman=n,
                candidate_minus_original_spearman=n["candidate"]-n["original"],
                candidate_minus_no_cnot_spearman=n["candidate"]-n["no_cnot"],strict_wins=wins,
                median_raw_gradient_1_minus_cosine=median,noncancelling_pairs_of_36=noncancelling)


def bench(windows):
    edges=torch.tensor(NATIVE)
    results={}
    backends={"parity_transfer":paired_fidelity,"dense":dense_fidelity}
    for k,arr in (("first_window",windows[:1]),("all_six_windows",windows)):
        s=torch.stack([a[1] for a in arr]).requires_grad_(True)
        t=torch.stack([a[2] for a in arr])
        looks={m:{"forward":[],"backward":[]} for m in backends}
        for turn in range(81):
            order=tuple(backends) if turn%2==0 else tuple(reversed(backends))
            for method in order:
                start=time.perf_counter_ns()
                v=relation(s,t,edges,backends[method])[0].sum()
                fwd=time.perf_counter_ns()
                g=torch.autograd.grad(v,s)[0]
                bwd=time.perf_counter_ns()
                if turn>=20:
                    looks[method]["forward"].append(fwd-start)
                    looks[method]["backward"].append(bwd-fwd)
                del v,g
        pair_count=len(arr)*4
        stats={}
        for m,d in looks.items():
            stats[m]={}
            for phase,vals in d.items():
                p10,median,p90=np.percentile(vals,(10,50,90)).tolist()
                stats[m][phase]=dict(median_ns=median,p10_ns=p10,p90_ns=p90,median_ns_per_ordered_pair=median/pair_count)
        results[k]=dict(ordered_pairs_per_role=pair_count,raw_ns=looks,stats=stats,warmups=20,repetitions=61)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    proc=psutil.Process()
    proc.cpu_affinity([1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT).decode().strip()
    args.output.mkdir(parents=False,exist_ok=False)
    start=time.perf_counter()
    source_hashes={f:sha(Path(__file__).with_name(f).read_bytes().replace(b"\r\n",b"\n")) for f in ("measure.py","circuit.py")}
    live=dict(pid=proc.pid,process_created_utc=datetime.fromtimestamp(proc.create_time(),tz=timezone.utc).isoformat(),
              measured_start_utc=dt(),source=revision,protocol=FREEZE,source_sha256_lf=source_hashes,
              torch=torch.__version__,numpy=np.__version__,affinity=proc.cpu_affinity(),threads=torch.get_num_threads())
    dump(args.output/"START.json",live)
    print(json.dumps(live),flush=True)
    try:
        fixtures=structural()
        near=epsilon_checks()
        windows,cache=data()
        rows,arec=reconstruct(windows)
        fd=directional_fds(windows[0][1],windows[0][2])
        decision=eligibility(rows)
        timing=bench(windows)
        outfile=args.output/"raw-gradients-fp64.npz"
        with outfile.open("xb") as f:
            np.savez_compressed(f,**arec)
        manifest={k:{"shape":list(x.shape),"dtype":str(x.dtype),"sha256":sha(x.tobytes())} for k,x in arec.items()}
        assert not torch.cuda.is_initialized()
        dump(args.output/"result.json",dict(provenance=live,structural=fixtures,epsilon=near,windows=rows,decision=decision,
            finite_differences_first_window=fd,benchmark=timing,raw_gradient_members=manifest,
            raw_gradient_archive_sha256=sha(outfile.read_bytes()),authentic_cache=cache,signed_teacher_field=FIELD,
            signed_teacher_field_sha256=FIELD_HASH,finished_utc=dt(),measured_seconds=time.perf_counter()-start,
            peak_process_working_set_bytes=getattr(proc.memory_info(),"peak_wset",None),
            model_loads=0,model_updates=0,teacher_logits_reads=0,development_scores=0,cuda_initialized=False))
        print(json.dumps(decision,indent=2),flush=True)
    except BaseException as e:
        dump(args.output/"FAILURE.json",dict(reason=str(e),type=type(e).__name__,failed_utc=dt()))
        raise


if __name__=="__main__":
    main()
