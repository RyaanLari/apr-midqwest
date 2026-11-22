"""Replace only detached scalar relation targets on the exact warm native tape."""

from dataclasses import asdict
import hashlib
import time
from types import SimpleNamespace


EDGES=((0,1),(1,2),(0,1),(2,3))
TRIPLES=((0,1,2),(1,2,3))


def need(ok,message):
    if not ok:
        raise ValueError(message)


def vector_sha(vector):
    array=vector.detach().to("cpu").contiguous().numpy().astype("<f4",copy=False)
    return hashlib.sha256(array.tobytes()).hexdigest()


def semantic_plan(native,window):
    positions=native._eligible_positions(window)
    tag=f"{window.epoch}/{window.document_id}/{window.start}-{window.end}"
    keys=[native.features.TokenKey(tag,window.document_id,window.start+i,window.ids[i]) for i in positions]
    return {"keys":[asdict(k) for k in keys],"pairs":[p for p in EDGES if p[1]<len(keys)],
            "triples":[p for p in TRIPLES if p[2]<len(keys)]}


def scores(native,rows,pairs,trial,definitions,which):
    normalized=native.relations.prepare_rows(rows,trial.scale)
    return native.relations._values(normalized,pairs,trial.family,{},which,definitions,4)


def check_plan(base,native,window,assigned):
    support=semantic_plan(native,window)
    need(base.digest(support)==assigned["relation_sha256"] and len(support["pairs"])==assigned["pair_occurrences"],
         "First-B1 native relation identity or multiplicity differs from authenticated suffix.")
    return support


def capture_bank(base,native,helper,budget,api,plan,bundle,trial,output):
    """Independent teacher-only original vectors at the native FP16 forward boundary."""
    torch=base.torch
    reg,_,teacher,cfg,device,batches,*_=bundle
    teacher_targets={}
    sampled=[]
    calls=0
    peak_baseline={"allocated":torch.cuda.memory_allocated(device),"reserved":torch.cuda.memory_reserved(device)}
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    with torch.no_grad():
        for row,batch in zip(plan["rows"],batches[127:],strict=True):
            budget.guard()
            window=batch[0]
            support=check_plan(base,native,window,row)
            before=time.perf_counter()
            if support["pairs"]:
                ids,attention,mask=native.collate((window,),cfg.eos_token_id,device)
                expected=[window.first_target<=window.start+i+1<window.end for i in range(len(window.ids)-1)]
                need(ids[0].tolist()==list(window.ids) and bool(attention.all()) and mask[0].tolist()==expected,
                     "Teacher-only prepass must use the same native IDs and owned causal predictor mask.")
                with native._autocast(device):
                    ht=native._hidden(teacher,ids,attention)
                _,bank,keys=native._banks(ht,ht,window)
                need([asdict(k) for k in keys]==support["keys"],"Teacher-only bank identities differ.")
                indexed=native.features.indexed_pairs(bank.keys,support["pairs"])
                aligned=native.features.pair_features(bank,bank,indexed)
                value=scores(native,bank.values,aligned.teacher_indices,trial,reg["losses"],"teacher")
                calls+=1
                dtype=str(ht.dtype)
            else:
                value=torch.empty((0,),dtype=torch.float32,device=device)
                dtype=None
            exact=value.detach().cpu().contiguous()
            teacher_targets[row["step"]]=exact
            sampled.append({"logical_step":row["step"],"batch_sha256":row["batch_sha256"],
                     "relation_sha256":row["relation_sha256"],"source_pair_occurrences":len(support["pairs"]),
                     "source_B1_owned_tokens":window.owned,"teacher_forward":bool(support["pairs"]),
                     "hidden_dtype":dtype,"target_dtype":str(exact.dtype),"vector_sha256":vector_sha(exact),
                     "synchronizing_copy_wall_s":time.perf_counter()-before})
    torch.cuda.synchronize(device)
    bank=api.TargetBank.from_ordered(plan,teacher_targets)
    receipt=bank.receipt()
    need(len(sampled)==len(receipt["rows"])==127 and calls==126 and
         all(r["vector_sha256"]==expected["aligned_sha256"] for r,expected in zip(sampled,receipt["rows"],strict=True))
         and budget.attempts==budget.eval_attempted==0,
         "The one teacher-only capture and aligned target provenance differs.")
    helper.write_json(output/"aligned-teacher-capture.json",{
        "teacher_fp16_dtype":str(next(teacher.parameters()).dtype),"device":str(device),
        "precision":"native autocast FP16 and exact native FP32 relation values",
        "teacher_forwards":calls,"target_vectors":len(sampled),
        "owned_B1_positions_in_teacher_calls":sum(r["source_B1_owned_tokens"] for r in sampled if r["teacher_forward"]),
        "student_forwards":0,"optimizer_attempts":0,"development_scores":0,
        "elapsed_synchronized_wall_s":time.perf_counter()-start,"baseline_gpu_bytes":peak_baseline,
        "peak_gpu_bytes":{"allocated":torch.cuda.max_memory_allocated(device),"reserved":torch.cuda.max_memory_reserved(device)},
        "rows":sampled})
    helper.write_json(output/"target-bank.json",receipt)
    return bank,receipt


def same_assignment_witness(base,native,observer,student,teacher,optimizer,scaler,batch,pad,spec,definitions,
                            trial,source,owned_bank,device):
    """First registered fit B1, original same-window formula versus the adapter's identical targets."""
    torch=base.torch
    window=batch[0]
    before=observer.signature(torch,student,optimizer)
    amp_before=scaler.state_dict().copy()
    rng=observer.rng_state(torch,device)
    phase=time.perf_counter()
    ids,attention,mask=native.collate((window,),pad,device)
    exact_mask=[window.first_target<=window.start+i+1<window.end for i in range(len(window.ids)-1)]
    need(mask[0].tolist()==exact_mask,"Diagnostic predictor mask changed.")
    with torch.random.fork_rng(devices=[device.index]), torch.enable_grad():
        with native._autocast(device):
            hs=native._hidden(student,ids,attention)
            with torch.no_grad():
                ht=native._hidden(teacher,ids,attention)
        native_terms,native_support=native._semantic_terms(hs,ht,window,trial,spec,definitions,{})
        support=check_plan(base,native,window,source)
        need(base.digest(native_support)==base.digest(support),"Original and aligned adapter mask identity differ.")
        sb,tb,_=native._banks(hs,ht,window)
        pair=native.features.indexed_pairs(sb.keys,support["pairs"])
        paired=native.features.pair_features(tb,sb,pair)
        student_values=scores(native,sb.values,paired.student_indices,trial,definitions,"student")
        aligned=torch.tensor(owned_bank["aligned_values"],dtype=torch.float32,device=device)
        need(vector_sha(aligned)==owned_bank["aligned_sha256"] and not aligned.requires_grad,"Archived original vector differs.")
        replacement=native.baselines.relation_loss(student_values,aligned,delta=1.)
        original=native_terms["relation"]
        # Native unwrapped score route for a signed VJP on the whole raw student feature matrix.
        native_values=native.baselines.kernel_values(native.relations.prepare_rows(sb.values,trial.scale),
                       paired.student_indices,native.baselines.KernelSpec("trig_r1",n_qubits=4))
        cot=torch.tensor((.3,-.4,.8,-.6),dtype=torch.float32,device=device)
        v0=torch.autograd.grad(native_values@cot,hs,retain_graph=True)[0].float()
        v1=torch.autograd.grad(student_values@cot,hs,retain_graph=True)[0].float()
        signed=float((v0-v1).abs().max())
        actor=tuple(student.parameters())
        need(len(actor)==76,"Expected the original tied student parameter roster.")
        scaling=scaler.get_scale()
        # Apply the warm scale for each independent VJP, then compare unscaled FP32 master derivatives.
        def derivatives(value,keep):
            return torch.autograd.grad((4*scaling)*value,actor,allow_unused=True,retain_graph=keep)
        left=derivatives(original,True)
        right=derivatives(replacement,False)
        checked=0
        maxerr=0.
        for x,y in zip(left,right,strict=True):
            need((x is None)==(y is None),"Live aligned full parameter support differs.")
            if x is None:
                continue
            need(bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()),
                 "The same-window native preflight hit a nonfinite derivative.")
            maxerr=max(maxerr,float((x-y).abs().max())/scaling)
            checked+=x.numel()
        terms_diff=float((original-replacement).abs())
        need(terms_diff<=3e-7 and signed<=3e-7 and maxerr<=3e-7 and checked>0,
             "Replacing an original vector with itself must preserve the native value and parameter VJP.")
    torch.cuda.synchronize(device)
    need(before==observer.signature(torch,student,optimizer) and amp_before==scaler.state_dict()
         and observer.rng_hashes(rng)==observer.rng_hashes(observer.rng_state(torch,device))
         and all(p.grad is None for model in (teacher,student) for p in model.parameters()),
         "Fitting-only same-assignment witness changed actual model, optimizer, AMP or RNG state.")
    return {"step":source["step"],"first_B1_owned_targets":window.owned,"teacher_forwards":1,"student_forwards":1,
            "optimizer_updates":0,"scored_targets":0,"raw_scalar_error":terms_diff,"signed_raw_hidden_vjp_max_error":signed,
            "full_parameter_weighted_vjp_max_error":maxerr,"active_raw_parameter_coordinates_compared":checked,
            "scalar_uses_original_teacher_vector":True,"state_unchanged":True,"synchronized_wall_s":time.perf_counter()-phase}



def native_displaced(base,native,bank,assignment,receipt,batches):
    torch=base.torch
    index={id(batch):row for batch,row in zip(batches[127:],assignment["rows"],strict=True)}
    by_step={row["step"]:row for row in receipt["rows"]}
    need(len(index)==len(by_step)==127,"Missing immutable fit window assignments.")

    def train_update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration):
        need(id(windows) in index and len(windows)==4 and spec["n_qubits"]==4 and spec["microbatch_rows"]==1
            and definitions["huber_delta"]==1 and not calibration and
            (trial.family,trial.slot,trial.beta,trial.temperature,trial.relation_coefficient,trial.scale)==
            ("trig_r1",0,.5,2,4,1),"Native causal update or original objective differs.")
        selected=index[id(windows)]
        recorded=by_step[selected["step"]]
        calls=0
        def patched(hs,ht,window,used_trial,used_spec,used_definitions,used_calibration):
            nonlocal calls
            need(calls==0 and window is windows[0] and used_trial is trial and used_spec is spec
                 and used_definitions is definitions and used_calibration is calibration,
                 "A replacement is valid only at the first native B1 semantic call.")
            calls+=1
            support=check_plan(base,native,window,selected)
            if support["pairs"]:
                sb,tb,keys=native._banks(hs,ht,window)
                need([asdict(x) for x in keys]==support["keys"],"Live student/teacher native key alignment differs.")
                indexed=native.features.indexed_pairs(sb.keys,support["pairs"])
                matched=native.features.pair_features(tb,sb,indexed)
                live=scores(native,sb.values,matched.student_indices,trial,definitions,"student")
                with torch.no_grad():
                    aligned=scores(native,tb.values.detach(),matched.teacher_indices,trial,definitions,"teacher")
            else:
                live=hs.new_empty((0,),dtype=torch.float32)
                aligned=live.detach()
            displaced=bank.lookup(selected["step"],selected["batch_sha256"],selected["relation_sha256"],like=live)
            need(not displaced.requires_grad and not aligned.requires_grad
                 and vector_sha(aligned)==recorded["aligned_sha256"] and vector_sha(displaced)==recorded["displaced_sha256"]
                 and len(displaced)==len(support["pairs"]),"Live native teacher attestation or displaced scalar targets differ.")
            terms={}
            if support["pairs"]:
                need(live.requires_grad,"The native student relation must remain differentiable.")
                terms["relation"]=native.baselines.relation_loss(live,displaced,delta=1.)
            info={"step":selected["step"],"donor_step":recorded["donor_step"],"aligned_sha256":recorded["aligned_sha256"],
                  "displaced_sha256":recorded["displaced_sha256"],"native_live_aligned_matches_capture":True}
            return terms,{**support,"target_control":info}
        original=native._semantic_terms
        native._semantic_terms=patched
        try:
            result=native.train_update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration)
        finally:
            native._semantic_terms=original
        need(calls==1 and result["relation"]["target_control"]["step"]==selected["step"],
             "Exactly one native relation routing is required; all base teacher logits retain the original path.")
        return result

    return SimpleNamespace(train_update=train_update,evaluate=native.evaluate)
