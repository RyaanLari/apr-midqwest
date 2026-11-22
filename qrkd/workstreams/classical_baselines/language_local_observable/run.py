"""Authenticated six-window values, live HS1 adjoints and matched exact backend timing."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""

import numpy as np
import psutil
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"workstreams/classical_baselines/language_predictive_geometry"))
from probe import BATCHES, HIDDEN_COMMIT, SELECTED_DIR, blob, load_selected
from geometry import EDGES, NATIVE, midranks, spearman

from observable import EPSILON, WEIGHT, angles, dense_scores, exact_scores, loss_with_scores

FREEZE="3d00d7aaa7ce6cffd257b4551c0f4203ebb57ca7"
FIELD="7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4"
FIELD_PATH="handoff/language-minilm-v1/peer/w2-pred-geom-pre/result.json"
FIELD_HASH="6a7b6358827a8df4fba1bf8b50ed29ee08ec3417989e5213c8201b10ce134406"
SIGNED=(.3,-.4,.8,-.6)


def digest(x):
    value=x.detach().contiguous().numpy()
    return sha256(value.tobytes()).hexdigest()


def maxerr(a,b):
    return float((a.detach()-b.detach()).abs().max())


def data():
    raw=blob(ROOT,FIELD,FIELD_PATH)
    assert sha256(raw).hexdigest()==FIELD_HASH
    field=json.loads(raw)
    assert field["full_vocab_temperature"]==2 and tuple(field["batch_indices"])==BATCHES
    teacher,teacher_cache=load_selected(ROOT)
    manifest=json.loads(blob(ROOT,HIDDEN_COMMIT,SELECTED_DIR+"/manifest.json"))
    archive=blob(ROOT,HIDDEN_COMMIT,SELECTED_DIR+"/"+manifest["archive_file"])
    assert sha256(archive).hexdigest()==teacher_cache["archive_sha256"] and teacher_cache==field["cache"]
    students={a["batch_index"]:a for a in manifest["members"] if a["role"]=="student"}
    result=[]
    reference=field["rank_statistics"]["all_unique_edges"]["correlations"]
    with ZipFile(BytesIO(archive)) as z:
        for (b,t,k),metric,parent in zip(teacher,field["distance_rows"],reference,strict=True):
            assert metric["batch_index"]==parent["batch_index"]==b and metric["identity"]==k
            p=students[b]
            assert p["source_npz_key"]=="student_hidden"
            member=z.read(p["member"])
            assert len(member)==p["member_bytes"] and sha256(member).hexdigest()==p["member_sha256"]
            s=np.load(BytesIO(member),allow_pickle=False)
            assert s.shape==(4,384) and s.dtype==np.dtype("<f4") and s.flags.c_contiguous and np.isfinite(s).all()
            assert sha256(s.tobytes()).hexdigest()==p["selected_raw_sha256"]
            for u,row in enumerate(p["row_map"]):
                assert row["source_physical_window_index"]==0 and row["source_token_position"]==k["positions"][u]
                assert row["selected_row_index"]==u and row["source_key"]==k["keys"][u]
                assert sha256(s[u].tobytes()).hexdigest()==row["row_raw_sha256"]
            assert len(p["row_map"])==4 and all(math.isfinite(v) for v in metric["js_nats"])
            result.append((b,torch.from_numpy(s),torch.from_numpy(t),k,metric["js_nats"],parent["rank_spearman"]["row_l2_r1"]))
    return result,teacher_cache


def pair_path(s,t,method):
    pair=torch.tensor(NATIVE,device=s.device,dtype=torch.long)
    sv=s.clone().requires_grad_(True)
    tv=t.clone().requires_grad_(True)
    weighted,left,right=loss_with_scores(sv,tv,pair,method)
    weights=torch.tensor(SIGNED,dtype=left.dtype,device=s.device)
    weighted_grad,fixed_grad=torch.autograd.grad(weighted.sum(),(sv,tv),allow_unused=True,retain_graph=True)
    signed_grad=torch.autograd.grad((left*weights).sum(),sv,retain_graph=True)[0]
    # Independently collapse the duplicated occurrence's two signed coefficients.
    unique=torch.tensor((NATIVE[0],NATIVE[1],NATIVE[3]),device=s.device)
    cot=torch.tensor((SIGNED[0]+SIGNED[2],SIGNED[1],SIGNED[3]),device=s.device,dtype=s.dtype)
    equivalent=torch.autograd.grad((method(sv,unique)*cot).sum(),sv)[0]
    assert fixed_grad is None and not right.requires_grad
    assert torch.equal(left[...,0],left[...,2]) and torch.equal(right[...,0],right[...,2])
    assert torch.isfinite(weighted_grad).all() and torch.isfinite(signed_grad).all()
    return left,right,weighted,weighted_grad,signed_grad,equivalent


def parity(s,t,tol,grad_tol):
    dense=pair_path(s,t,dense_scores)
    actual=pair_path(s,t,exact_scores)
    errors=[maxerr(a,b) for a,b in zip(actual,dense,strict=True)]
    assert max(errors[:3])<=tol
    assert max(errors[3:])<=grad_tol
    duplicate=maxerr(actual[4],actual[5])
    assert duplicate<=grad_tol
    g=actual[3].detach()
    return dict(score_max_abs=max(errors[:2]),weighted_huber_abs=errors[2],
                weighted_raw_hidden_vjp_max_abs=errors[3],signed_score_raw_vjp_max_abs=errors[4],
                linked_duplicate_vjp_max_abs=duplicate,
                weighted_raw_hidden_grad_l2=float(g.double().norm()),
                signed_score_raw_hidden_grad_l2=float(actual[4].double().norm()),
                weighted_gradient_nonzero_coordinates=int(g.count_nonzero().item()),
                full_student_grad_coordinates=g.numel(),teacher_gradient_absent=True,
                weighted_raw_vjp_sha256=digest(actual[3]),signed_raw_vjp_sha256=digest(actual[4]),
                weighted_huber=float(actual[2].detach()),student_ordered_scores=actual[0].detach().tolist(),
                teacher_ordered_scores=actual[1].detach().tolist())


def finite_differences(s,t):
    pair=torch.tensor(NATIVE,dtype=torch.long)
    sl=s.clone().double().requires_grad_(True)
    tl=t.double()
    scalar=loss_with_scores(sl,tl,pair)[0]
    g=torch.autograd.grad(scalar,sl)[0]
    generator=torch.Generator(device="cpu").manual_seed(104729)
    ds=[torch.randn(sl.shape,dtype=sl.dtype,generator=generator) for _ in range(3)]
    ds=[x/x.norm() for x in ds]
    for m,n in ((0,0),(1,131),(3,383)):
        u=torch.zeros_like(sl);u[m,n]=1
        ds.append(u)
    records=[]
    with torch.no_grad():
        for d in ds:
            h=1e-5
            v0=loss_with_scores(sl+h*d,tl,pair,dense_scores)[0]
            v1=loss_with_scores(sl-h*d,tl,pair,dense_scores)[0]
            fd=float((v0-v1)/(2*h))
            ad=float((g*d).sum())
            assert math.isclose(fd,ad,abs_tol=1e-10,rel_tol=3e-5)
            records.append(dict(dense_fd=fd,contracted_adjoint=ad,abs_error=abs(fd-ad)))
    return records


def synthetic():
    rng=torch.Generator(device="cpu").manual_seed(610473)
    s=torch.randn((4,384),dtype=torch.float64,generator=rng)
    t=torch.randn((4,768),dtype=torch.float64,generator=rng)
    out={"ordinary_fp64":parity(s,t,1e-11,1e-11),
         "ordinary_fp32":parity(s.float(),t.float(),3e-6,3e-7)}
    same=s[0:1].repeat(4,1).requires_grad_(True)
    edges=torch.tensor(NATIVE)
    equal,actual,target=loss_with_scores(same,same,edges)
    eg=torch.autograd.grad(equal,same)[0]
    assert equal.item()==0 and eg.abs().max().item()==0 and not target.requires_grad
    assert not (actual.detach()==1).all()
    # One row contains two nonzero bins, uniformly expanded into the raw space.
    direction=torch.zeros(384,dtype=s.dtype);direction[:12]=.51;direction[12:24]=.37;direction[24:36]=-.11
    clamps={}
    for label,values in (("zero",(0.,0.)),("below",(.2,-.1)),("above",(1.6,.2))):
        row=torch.zeros(384,dtype=s.dtype)
        row[:12]=values[0];row[12:24]=values[1]
        raw=s.clone();raw[0]=EPSILON*row;raw.requires_grad_(True)
        objective=loss_with_scores(raw,t,edges)[0]
        g=torch.autograd.grad(objective,raw)[0]
        reference=loss_with_scores(raw,t,edges,dense_scores)[0]
        gd=torch.autograd.grad(reference,raw)[0]
        h=1e-5
        step=torch.zeros_like(raw);step[0]=h*EPSILON*direction
        f0=loss_with_scores(raw+step,t,edges,dense_scores)[0]
        f1=loss_with_scores(raw-step,t,edges,dense_scores)[0]
        actual=float((g[0]*direction).sum()*EPSILON)
        finite=float(((f0-f1)/(2*h)).detach())
        error=maxerr(g*EPSILON,gd*EPSILON)
        assert math.isfinite(actual) and error<=1e-11 and math.isclose(actual,finite,rel_tol=3e-5,abs_tol=1e-10)
        clamps[label]=dict(epsilon_scaled_autograd=actual,dense_central_fd=finite,scaled_dense_vjp_max_abs=error)
    q=torch.zeros((1,384),dtype=s.dtype);q[0,:12]=1
    at=(q*EPSILON).requires_grad_(True)
    y=angles(at)[0,0]
    der=float((torch.autograd.grad(y,at)[0]*q).sum()*EPSILON)
    h=1e-5
    lhs=float((y.detach()-angles(q*EPSILON*(1-h))[0,0])/h)
    rhs=float((angles(q*EPSILON*(1+h))[0,0]-y.detach())/h)
    assert abs(lhs-1)<1e-9 and abs(rhs)<1e-9 and abs(der)<1e-9
    # Mathematical one-layer reference with both one-wire pure and mixed endpoints.
    out.update(zero_and_epsilon_scaled=clamps,equal_nonunit_diag=float(target.flatten()[0]),
               exact_kink=dict(left_radial=lhs,right_radial=rhs,chosen_radial_derivative=der),
               equal_rows_weighted_loss=0.,equal_rows_raw_gradient=0.)
    return out


def ranks_by_row(rows):
    unique=torch.tensor(EDGES,dtype=torch.long)
    diag=torch.tensor([(j,j) for j in range(4)],dtype=torch.long)
    frames=[]
    for b,s,t,identity,js,old in rows:
        with torch.no_grad():
            hs=exact_scores(t.double(),unique)
            nc=exact_scores(t.double(),unique,entangled=False)
            sc=dense_scores(t.double(),unique)
            nc_sc=dense_scores(t.double(),unique,entangled=False)
            dense_err=maxerr(hs,sc)
            noc_err=maxerr(nc,nc_sc)
            assert dense_err<=1e-11 and noc_err<=1e-11
            diag_hs=exact_scores(t.double(),diag)
            pure=exact_scores(t.double(),diag,entangled=False)
            assert maxerr(pure,torch.ones_like(pure))<1e-12
        j_rank=midranks(js)
        e_rank=midranks((1-hs).tolist())
        n_rank=midranks((1-nc).tolist())
        q=parity(s,t,3e-6,3e-7)
        frames.append(dict(batch_index=b,identity=identity,teacher_js_nats=js,retained_global_row_l2_spearman=old,
                           hs1_spearman=spearman(j_rank,e_rank),no_cnot_hs1_spearman=spearman(j_rank,n_rank),
                           hs1_offdiag_kernel=hs.tolist(),no_cnot_offdiag_kernel=nc.tolist(),
                           hs1_unnormalized_teacher_diagonal=diag_hs.tolist(),no_cnot_teacher_diagonal=pure.tolist(),
                           hs1_distance_midranks=e_rank.tolist(),no_cnot_distance_midranks=n_rank.tolist(),
                           predictive_js_midranks=j_rank.tolist(),dense_offdiag_hs1_max_abs=dense_err,
                           dense_offdiag_no_cnot_hs1_max_abs=noc_err,weighted_huber_fp32=q,
                           weighted_huber_fp64=parity(s.double(),t.double(),1e-11,1e-11)))
    return frames


def gate(records):
    method=("retained_global_row_l2_spearman","hs1_spearman","no_cnot_hs1_spearman")
    if tuple(r["batch_index"] for r in records)!=BATCHES:
        return dict(eligible=False,reason="missing or reordered fit windows")
    if any(r[m] is None or not math.isfinite(r[m]) for r in records for m in method):
        return dict(eligible=False,reason="undefined required rank")
    live=all(math.isfinite(v) and v>0 for v in (r["weighted_huber_fp32"]["weighted_raw_hidden_grad_l2"] for r in records))
    original,hs,no=[statistics.mean(r[m] for r in records) for m in method]
    improve=sum(r["hs1_spearman"]>r["retained_global_row_l2_spearman"] for r in records)
    checks=dict(mean_hs1_at_least_global_plus_005=hs>=original+.05,at_least_four_strict_increases=improve>=4,
                mean_at_least_no_cnot=hs>=no,all_finite_nonzero_student_raw_gradients=live)
    return dict(eligible=all(checks.values()),checks=checks,mean_global_row_l2=original,mean_hs1=hs,
                mean_no_cnot_hs1=no,mean_delta_hs1_minus_global=hs-original,
                mean_delta_hs1_minus_no_cnot=hs-no,strict_hs1_wins_vs_global=improve)


def stored_for_backward(student,teacher,pairs,method):
    # Measure tracked autograd dependence, excluding raw inputs and pair IDs already supplied.
    baseline={x.untyped_storage().data_ptr() for x in (student,teacher,pairs)}
    handles=[]
    def pack(tensor):
        handles.append(tensor)
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda v:v):
        loss=loss_with_scores(student,teacher,pairs,method)[0].sum()
    unique={t.untyped_storage().data_ptr():t.untyped_storage().nbytes()
            for t in handles if t.untyped_storage().data_ptr() not in baseline}
    saved=sum(t.numel()*t.element_size() for t in handles)
    return dict(saved_tensor_records=len(handles),logical_bytes_counting_each_record=saved,
                unique_non_input_storage_bytes=sum(unique.values()),unique_non_input_storage_count=len(unique),
                retained_loss_graph=loss.requires_grad)


def benchmark(rows):
    methods={"closed_xz":exact_scores,"dense_partial_trace":dense_scores}
    pairs=torch.tensor(NATIVE)
    out={}
    for name,rr in (("first_real_window",rows[:1]),("six_real_windows",rows)):
        ss=torch.stack([r[1] for r in rr]).float().requires_grad_(True)
        tt=torch.stack([r[2] for r in rr]).float().detach()
        raw={m:{"forward_ns":[],"backward_ns":[]} for m in methods}
        count=len(rr)*len(NATIVE)
        for turn in range(131):
            order=tuple(methods) if turn%2==0 else tuple(reversed(methods))
            for m in order:
                begin=time.perf_counter_ns()
                scalar=loss_with_scores(ss,tt,pairs,methods[m])[0].sum()
                at=time.perf_counter_ns()
                grad=torch.autograd.grad(scalar,ss)[0]
                stop=time.perf_counter_ns()
                if turn>=30:
                    raw[m]["forward_ns"].append(at-begin)
                    raw[m]["backward_ns"].append(stop-at)
                del scalar,grad
        stats={}
        for m,val in raw.items():
            stats[m]={}
            for phase,times in val.items():
                p10,med,p90=np.percentile(times,[10,50,90]).tolist()
                stats[m][phase]=dict(p10_ns=p10,median_ns=med,p90_ns=p90,
                                     median_ns_per_ordered_pair=med/count)
            stats[m]["backward_saved_storage"]=stored_for_backward(ss,tt,pairs,methods[m])
        out[name]=dict(window_ids=[r[0] for r in rr],ordered_pairs_per_role=count,paired_teacher_plus_student=True,
                       timed_repetitions=101,warmups=30,raw=raw,stats=stats)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cpu",type=int,required=True)
    args=p.parse_args()
    proc=psutil.Process()
    proc.cpu_affinity([args.cpu])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.perf_counter()
    rows,archive=data()
    test=synthetic()
    frames=ranks_by_row(rows)
    fd=finite_differences(rows[0][1],rows[0][2])
    result=dict(protocol=FREEZE,field_source=FIELD,field_result_sha256=FIELD_HASH,authentic_cache=archive,rows=frames,
                decision=gate(frames),synthetic=test,independent_directional_finite_differences=fd,benchmark=benchmark(rows),
                cpu_affinity=proc.cpu_affinity(),torch_threads=torch.get_num_threads(),torch=torch.__version__,
                numpy=np.__version__,cuda_initialized=torch.cuda.is_initialized(),
                model_loads=0,new_scores=0,model_updates=0,teacher_logits_opened=0,
                process_peak_working_set_bytes=getattr(proc.memory_info(),"peak_wset",None),
                observed_seconds=time.perf_counter()-start)
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["decision"],indent=2))


if __name__=="__main__":
    main()
