"""Measure the frozen W2-GMATCH-R1 coefficient without updating either model."""
import hashlib
import json
import math
import time

SEED = 209837
DROPOUT_SEED = 14839716184219981922
INIT = "d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
GPU_TEACHER = "50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
ANCHOR_HASHES = (
    "b6a3ffc7b8dbe979a731516ed5499ae216963cdd759c01d668fea5eb22146a5f",
    "9ad907a79118cad0b68391e2040ea702c34f864bcdac64885120dd24fa1222a6",
    "06078319673756f4b912a1be3bcfc22adaf8d1ae3a71734c3ecf19bb89db663f",
    "3dd982f8d2c770074977f54813920effa9417600e3152b8e05ac2dee168d206f",
)
OWNED = (319, 256, 256, 256)
EDGES = ((0,1),(1,2),(0,1),(2,3))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(obj):
    data=json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def roster(batch):
    return [{"epoch":w.epoch,"document_id":w.document_id,"start":w.start,"end":w.end,"first_owned":w.first_target,
             "input_token_ids_sha256":digest(w.ids)} for w in batch]


def fit_coefficient(anchors):
    """Use sums of squared norms of unweighted relation gradients. Accept exactly four rows."""
    need(len(anchors)==4 and [a["anchor_index"] for a in anchors]==list(range(4)), "Need the four fixed ordered anchors.")
    s=[float(a["sparse_sq"]) for a in anchors]
    c=[float(a["covered_sq"]) for a in anchors]
    need(all(math.isfinite(x) and x>0 for x in s+c),"Nonfinite or zero relation-gradient energy.")
    s2,c2=math.fsum(s),math.fsum(c)
    strength=4*math.sqrt(c2/s2)
    ratio=strength*math.sqrt(s2)/(4*math.sqrt(c2))
    need(math.isfinite(strength) and strength>0 and abs(ratio-1)<=2e-12,"Joint norm equality failed.")
    return {"lambda_sparse":strength,"lambda_covered":4.,"sum_sparse_sq":s2,"sum_covered_sq":c2,
            "joint_scaled_norm_ratio":ratio,"matched_sparse_to_covered_norm_at_each_anchor":
            [strength*math.sqrt(a)/(4*math.sqrt(b)) for a,b in zip(s,c)]}


def geometry_from_gradients(ordinary, sparse, covered):
    """Reduce three aligned tensor sequences; None marks a zero on that same parameter roster."""
    import torch
    need(len(ordinary)==len(sparse)==len(covered)>0,"Gradient rosters disagree.")
    terms=[[] for _ in range(6)]
    for block in zip(ordinary,sparse,covered):
        first=next((g for g in block if g is not None),None)
        if first is None:
            continue
        need(all(g is None or g.shape==first.shape for g in block),"Gradient shape mismatch.")
        flat=[None if g is None else g.detach().view(-1) if g.is_contiguous() else g.detach().reshape(-1) for g in block]
        for k in range(0,first.numel(),131072):
            seg=[None if g is None else g[k:k+131072].to(device="cpu",dtype=torch.float64) for g in flat]
            for dest,(i,j) in zip(terms,((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                if seg[i] is not None and seg[j] is not None:
                    dest.append(torch.dot(seg[i],seg[j]).item())
    b2,s2,c2,bs,bc,sc=map(math.fsum,terms)
    need(all(math.isfinite(x) for x in (b2,s2,c2,bs,bc,sc)) and min(b2,s2,c2)>0,"Invalid full parameter gradient.")
    nb,ns,nc=map(math.sqrt,(b2,s2,c2))
    return {"ordinary_sq":b2,"sparse_sq":s2,"covered_sq":c2,"ordinary_l2":nb,"sparse_l2":ns,"covered_l2":nc,
            "dot_ordinary_sparse":bs,"dot_ordinary_covered":bc,"dot_sparse_covered":sc,
            "cos_ordinary_sparse":bs/(nb*ns),"cos_ordinary_covered":bc/(nb*nc),"cos_sparse_covered":sc/(ns*nc),
            "sparse_lambda4_to_ordinary_norm":4*ns/nb,"covered_lambda4_to_ordinary_norm":4*nc/nb}


def _gradients(torch, scalar, params, numerical_scale, retain_graph):
    need(bool(torch.isfinite(scalar)),"Nonfinite calibration scalar.")
    gradients=torch.autograd.grad(numerical_scale*scalar,params,allow_unused=True,retain_graph=retain_graph)
    # Cached tensors stay on host. The AMP scale is a fixed power of two and is removed before reduction.
    return [None if g is None else g.detach().to(dtype=torch.float32,device="cpu").div(numerical_scale) for g in gradients]


def _add(target, source, weight):
    for i,g in enumerate(source):
        if g is None:
            continue
        if target[i] is None:
            target[i]=g.mul(weight)
        else:
            target[i].add_(g,alpha=weight)


def _anchor(native,teacher,student,batch,spec,definitions,trial,pad_id,params,guard):
    import torch
    device=params[0].device
    eligible=[tuple(native._eligible_positions(w)) for w in batch]
    edges=[[(i,j) for i,j in EDGES if j<len(pos)] for pos in eligible]
    counts=[len(ps) for ps in edges]
    edge_total=sum(counts)
    need(counts[0]>0 and edge_total>0,"The fixed anchor has an empty sparse or covered relation.")
    target_count=sum(w.owned for w in batch)
    numerical_scale=65536. if device.type=="cuda" else 1.
    ordinary=[None]*len(params);covered=[None]*len(params);sparse=None
    raw_rows=[];ce_sum=0.;kd_sum=0.
    for j,w in enumerate(batch):
        if guard:
            guard()
        ids,attention,mask=native.collate([w],pad_id,device)
        got_mask=mask.detach().cpu()[0].tolist()
        need(got_mask==[w.first_target<=w.start+k+1<w.end for k in range(len(w.ids)-1)]
             and all(got_mask[k] for k in eligible[j]),"Causal predictor ownership mismatch.")
        need(ids[0].tolist()==list(w.ids) and bool(attention.all()),"Input, microbatch width or padding changed.")
        with native._autocast(device):
            hs=native._hidden(student,ids,attention)
            with torch.no_grad():
                ht=native._hidden(teacher,ids,attention)
        need(hs.requires_grad and not ht.requires_grad,"Hidden gradient role mismatch.")
        ce,kd=native.tiled_token_sums(student,teacher,hs,ht,ids,mask,tile=spec["head_tile_tokens"],temperature=2,kd=True)
        value=0.
        if counts[j]:
            terms,plan=native._semantic_terms(hs,ht,w,trial,spec,definitions,{})
            need(set(terms)=={"relation"} and [tuple(edge) for edge in plan["pairs"]]==edges[j],"R1 edges/semantic term changed.")
            expected_keys=[(w.document_id,w.start+k,int(w.ids[k])) for k in eligible[j]]
            need([(v["document_id"],v["offset"],v["token_id"]) for v in plan["keys"]]==expected_keys,"Mismatched token keys.")
            value=terms["relation"].detach().item()
            row_grad=_gradients(torch,terms["relation"],params,numerical_scale,True)
            if j==0:
                sparse=row_grad
            _add(covered,row_grad,counts[j]/edge_total)
            del row_grad
        bg=_gradients(torch,(.5*ce+.5*kd)/target_count,params,numerical_scale,False)
        _add(ordinary,bg,1.)
        ce_sum+=float(ce.detach());kd_sum+=float(kd.detach())
        raw_rows.append({"positions":eligible[j],"ordered_pairs":edges[j],"count":counts[j],"raw_mean_huber":value,
                         "owned":w.owned,"sample_id":f"{w.epoch}/{w.document_id}/{w.start}-{w.end}",
                         "ids_attention_owned_sha256":digest({"ids":ids.tolist(),"attention":attention.tolist(),"owned_mask":mask.tolist()}),
                         "student_tap_dtype":str(hs.dtype),"teacher_tap_dtype":str(ht.dtype)})
        del bg,hs,ht,ce,kd
    return {**geometry_from_gradients(ordinary,sparse,covered),"ordered_windows":roster(batch),"rows":raw_rows,
            "owned_targets":target_count,"edge_occurrences":edge_total,"sparse_huber":raw_rows[0]["raw_mean_huber"],
            "covered_huber":math.fsum(r["count"]*r["raw_mean_huber"] for r in raw_rows)/edge_total,
            "ce_sum":ce_sum,"temperature_scaled_kl_sum":kd_sum,"ordinary_loss":(.5*ce_sum+.5*kd_sum)/target_count}


def calibrate_loaded(base,native,teacher,student,batches,spec,definitions,trial,pad_id,dropout_seed,*,guard=None,on_anchor=None):
    """Bind four initial LU1 B4s and return scalar weights and signed geometry. No optimizer or .grad accumulation."""
    import torch
    t0=time.monotonic()
    need(len(batches)>=4 and int(dropout_seed)==DROPOUT_SEED,"Missing fixed B4s or wrong RNG.")
    selected=list(batches[:4])
    need(tuple(digest(roster(batch)) for batch in selected)==ANCHOR_HASHES,"The first four native fit anchors differ.")
    need(tuple(sum(w.owned for w in b) for b in selected)==OWNED,"Wrong four target counts.")
    need((spec["logical_rows"],spec["microbatch_rows"],spec["n_qubits"],spec["dropout"],definitions["huber_delta"])==(4,1,4,0,1),
         "Changed registered architecture, Huber or microbatch format.")
    need((trial.family,trial.scale,trial.temperature,trial.beta)==("trig_r1",1,2,.5),"Changed loss family, temperature, beta or input scale.")
    params=tuple(p for p in student.parameters() if p.requires_grad)
    need(len(params)==76 and sum(p.numel() for p in params)==30339456 and len({id(p) for p in params})==76,
         "The unique student parameter roster changed.")
    need(student.training and not teacher.training and all(not p.requires_grad for p in teacher.parameters()),
         "Calibration requires a native training-mode initialized student and frozen evaluation teacher.")
    need(all(p.grad is None for p in (*params,*teacher.parameters())),"Calibration requires a fresh actor with no stale gradients.")
    device=params[0].device
    need(device.type in ("cpu","cuda") and all(p.device==device and p.dtype==torch.float32 for p in params),"Student precision/device changed.")
    tdtype=torch.float16 if device.type=="cuda" else torch.float32
    need(all(p.device==device and p.dtype==tdtype for p in teacher.parameters()),"Teacher precision/device changed.")
    need(base.model_digest(student)==INIT,"Student initialization fingerprint differs.")
    teacher_digest=base.model_digest(teacher)
    if device.type=="cuda":
        need(teacher_digest==GPU_TEACHER,"Unexpected native FP16 teacher.")
    records=[]
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
    with torch.enable_grad(),torch.random.fork_rng(devices=devices):
        # Set only the CPU generator and the selected CUDA generator in a multi-GPU host.
        torch.random.default_generator.manual_seed(int(dropout_seed))
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(int(dropout_seed))
        for j,batch in enumerate(selected):
            row=_anchor(native,teacher,student,batch,spec,definitions,trial,pad_id,params,guard)
            row.update(anchor_index=j,window_digest=ANCHOR_HASHES[j])
            if on_anchor:
                # Callback mutations cannot change the canonical coefficient.
                on_anchor(json.loads(json.dumps(row,allow_nan=False)))
            records.append(row)
    need(base.model_digest(student)==INIT and base.model_digest(teacher)==teacher_digest,"Model values changed in calibration.")
    need(all(p.grad is None for p in (*params,*teacher.parameters())),"A parameter .grad buffer was populated.")
    return {**fit_coefficient(records),"anchors":records,"device":str(device),"student_dtype":str(params[0].dtype),
            "teacher_dtype":str(tdtype),"teacher_tensor_sha256":teacher_digest,"initialization_sha256":INIT,"fit_tape_sha256":TAPE,
            "dropout_seed":int(dropout_seed),"seed":SEED,"torch":torch.__version__,"native_forward_autocast":device.type=="cuda",
            "isolated_numerical_scale":65536. if devices else 1.,"independent_gradients":"full-parameter ordinary KD, unweighted sparse and occurrence-weighted covered; fp32 host accumulation, fp64 norms and signed dot products",
            "optimizer_updates":0,"development_scores":0,"wall_s":time.monotonic()-t0}
