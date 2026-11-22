"""Paired native-coordinate error, update fidelity, cache and deployment costs."""
import statistics

from common import *
from common import sur


def norm(t):
    return float(torch.linalg.vector_norm(t))


def gradient_scores(g,ref):
    flat=g.reshape(-1);t=ref.reshape(-1)
    ng,nr=norm(flat),norm(t)
    return dict(relative=norm(flat-t)/max(nr,1e-8),cosine=float(flat @ t)/max(ng*nr,1e-30) if max(ng,nr)>1e-8 else 1.,
                ref_norm=nr,model_norm=ng)


def paired(raw,pairs,m):
    s=time.perf_counter()
    x,y=(raw[pairs[:,q]].detach().requires_grad_() for q in (0,1))
    value=m(sur.coordinates(x,m.target),sur.coordinates(y,m.target))
    gx,gy=torch.autograd.grad(value.sum(),(x,y))
    return (value.detach(),torch.stack((gx.flatten(1),gy.flatten(1)),dim=1).detach()),time.perf_counter()-s


def error(pred,truth):
    v,g=pred
    u,t=truth
    delta=(v-u).abs()
    dev=(g-t).flatten(1).norm(dim=1)
    rn=t.flatten(1).norm(dim=1)
    gn=g.flatten(1).norm(dim=1)
    cos=(g*t).flatten(1).sum(1)/(rn*gn).clamp_min(1e-30)
    valid=(rn>1e-8)&(gn>1e-8)
    return dict(value_rmse=float(delta.square().mean().sqrt()),value_p95=float(delta.quantile(.95)),
                value_max=float(delta.max()),raw_gradient=gradient_scores(g,t),
                pair_relative_p95=float((dev/rn.clamp_min(1e-8)).quantile(.95)),
                pair_cosine_p05=float(cos[valid].quantile(.05)) if valid.any() else None,
                stationary_reference=int((rn<=1e-8).sum()),stationary_candidate=int((gn<=1e-8).sum()),
                per_pair_abs=delta.tolist(),per_pair_relative=(dev/rn.clamp_min(1e-8)).tolist(),
                per_pair_cosine=[v if flag else None for v,flag in zip(cos.tolist(),valid.tolist())])


def update(student,teacher,pairs,count):
    u,g=student
    cot=(u-teacher).clamp(-1,1)/len(pairs)
    force=g*cot[:,None,None]
    result=torch.zeros(count,g.shape[-1],dtype=g.dtype)
    for j in (0,1):
        result.index_add_(0,pairs[:,j],force[:,j])
    return result


def times(call):
    elapsed=[]
    for _ in range(4):
        start=time.perf_counter()
        call()
        elapsed.append(time.perf_counter()-start)
    return dict(cold_s=elapsed[0],warm_s=statistics.median(elapsed[1:]),warm_samples_s=elapsed[1:])


def timing(raw,student_raw,pairs,ids,manifest_digest,teacher_model,student_model):
    # A batch holds 64 allowed pairs; recompute the identity over its ordered occurrences
    # at each lookup. The frozen teacher and its feature view are bound by the manifest.
    version=hashlib.sha256()
    for key,value in sorted(teacher_model.state_dict().items()):
        version.update(key.encode()); version.update(value.detach().numpy().tobytes())
    frozen_teacher=version.hexdigest()
    def cache_key():
        return (manifest_digest,teacher_model.target,teacher_model.kind,frozen_teacher,ids_digest(ids))
    def generate():
        with torch.no_grad():
            return teacher_model.from_rows(sur.coordinates(raw,teacher_model.target),pairs)
    target={}
    def materialize():
        target[cache_key()]=generate()
    materialize_time=times(materialize)
    def hit():
        return target[cache_key()]
    hit_time=times(hit)
    t=hit()
    def live():
        x=student_raw.detach().requires_grad_()
        values=student_model.from_rows(sur.coordinates(x,student_model.target),pairs)
        loss=torch.nn.functional.smooth_l1_loss(values,t)
        return torch.autograd.grad(loss,x)[0]
    live_time=times(live)
    B=len(raw);P=len(pairs)
    def oracle(m):
        if m.kind=="NY":
            return B*len(m.landmark_states)
        return P if m.kind=="DIRECT" else 0
    return dict(teacher_materialize=materialize_time,cache_lookup=hit_time,live_student_vjp=live_time,
                cache_value_bytes=t.numel()*t.element_size(),cache_key_digest=cache_key()[-1],teacher_surrogate_sha256=frozen_teacher,
                timed_calls_per_route=4,live_query_counts_per_call={"teacher_value_oracle":oracle(teacher_model),
                "student_value_oracle":oracle(student_model),"student_cross_or_pair_vjp_terms":oracle(student_model),
                "raw_adapted_rows_per_side":B,"pair_occurrences":P},teacher_cache_hits_bench=5,
                instrument_note="Standalone live timer receives a detached target. Add fresh materialization or validated cache-hit time when composing the step.")


def holdout(args,late=False):
    for name in BANKS:
        b=bank(args,name)
        cohorts=["late"] if late else ["fit","validation"]
        for cohort in cohorts:
            steps=b.steps if late else b.steps[:2] if cohort=="validation" else [0]
            for target in TARGETS:
                # Teacher readiness: group IDs and immutable teacher weights are the same across the student steps.
                teacher_cache={}
                for step in steps:
                    started=time.perf_counter()
                    cell=b.load(cohort,step,purpose={"fit":"fit","validation":"validate","late":"late_score"}[cohort])
                    pairs=np.array(partition(cell)[0][1][:64]) if cohort=="fit" else cell.pairs[:64]
                    selected,local=np.unique(pairs,return_inverse=True)
                    p=torch.tensor(local.reshape(-1,2),dtype=torch.long)
                    keys=tuple(cell.keys[i] for i in selected)
                    ids=[(keys[i],keys[j]) for i,j in p.tolist()]
                    raw={role:torch.tensor(getattr(cell,role)[selected],dtype=torch.float64) for role in ROLES}
                    d=dict(**identity(),bank=name,target=target,step=step,cohort=cohort,bank_manifest=BANKS[name][1],
                           keys=keys,pairs=p.tolist(),pair_order_sha256=ids_digest(ids),unique_rows=len(keys),pairs_count=len(p),
                           load_prepare_seconds=time.perf_counter()-started,records={},source_label_access=False)
                    cases=[(kind,"base") for kind in BASE]+[(k,s) for s in STAGES for k in FITTED]
                    for kind,stage in cases:
                        start=time.perf_counter()
                        uid=kind+"-"+stage
                        tm=model(fit_path(args.out,name,target,"teacher"),kind,stage,target)
                        load_t=time.perf_counter()-start
                        start=time.perf_counter()
                        sm=model(fit_path(args.out,name,target,"student"),kind,stage,target)
                        load_s=time.perf_counter()-start
                        cost_load=load_t+load_s
                        if uid in teacher_cache:
                            tv=teacher_cache[uid];tcost=0.
                        else:
                            tv,tcost=paired(raw["teacher"],p,tm)
                            teacher_cache[uid]=tv
                        sv,scost=paired(raw["student"],p,sm)
                        if kind=="DIRECT":
                            reference_t,reference_s=tv,sv
                            full=update(sv,tv[0],p,len(keys))
                        smet=error(sv,reference_s)
                        tmet=error(tv,reference_t)
                        def loss_metrics(s,t):
                            force=update(s,t[0],p,len(keys))
                            return gradient_scores(force,full)
                        timings=timing(raw["teacher"],raw["student"],p,ids,BANKS[name][1],tm,sm)
                        def accounting(m,charged):
                            if not charged:
                                return dict(exact_value_pairs=0,exact_vjp_pair_terms=0,direct_roles=0,cache_hit=True)
                            terms=2*len(p)*len(m.landmark_states) if m.kind=="NY" else len(p) if m.kind=="DIRECT" else 0
                            return dict(exact_value_pairs=terms,exact_vjp_pair_terms=terms,direct_roles=int(m.kind=="DIRECT"),cache_hit=False)
                        d["records"][uid]=dict(kind=kind,stage=stage,teacher=tmet,student=smet,teacher_value_sd=float(tv[0].std(unbiased=False)),
                                             student_value_sd=float(sv[0].std(unbiased=False)),update={
                                              "approx_teacher_only":loss_metrics(reference_s,tv),
                                              "approx_student_only":loss_metrics(sv,reference_t),"both":loss_metrics(sv,tv)},
                                             role_evaluation_s={"teacher":tcost,"student":scost},load_state_s=cost_load,load_role_seconds={"teacher":load_t,"student":load_s},
                                             evaluation_queries={"teacher":accounting(tm,tcost>0),"student":accounting(sm,True)},
                                             timing=timings)
                        if kind=="STRUCT":
                            assert max(smet["value_max"],tmet["value_max"])<1e-10
                            assert max(smet["raw_gradient"]["relative"],tmet["raw_gradient"]["relative"])<1e-8
                    d["peak_process_working_set_bytes"]=PROCESS.memory_info().peak_wset
                    d["wall_seconds"]=time.perf_counter()-started
                    save(args.out/cohort/f"{name}-{target}-{step}.json",d)
                    print(cohort,name,target,step,"seconds",round(d["wall_seconds"],2),flush=True)
