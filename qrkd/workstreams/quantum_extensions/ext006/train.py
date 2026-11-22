"""Paired end-to-end CNN fits and real validation predictions on both views."""
import copy

from common import *


def loaded(args,meta):
    result={}
    for tag,s in meta["cells"].items():
        setup=time.perf_counter()
        p=args.out/s["data_file"]
        assert sha256(p)==s["data_sha256"]
        a=torch.load(p,map_location="cpu",weights_only=True)
        assert tdigest(a["images"])==s["image_tensor_sha256"] and tdigest(a["teacher"])==s["logit_sha256"]
        a["rows"]=s["rows"];a["caches"]={};a["contexts"]={}
        a["shared_reload_s"]=time.perf_counter()-setup
        a["cache_reload_s"]={}
        for kind,v in s["caches"].items():
            c=TargetContext(**v["context"])
            a["contexts"][kind]=c
            a["caches"][kind],a["cache_reload_s"][kind]=timed(lambda:TargetCache.load(args.out/v["file"],sha256=v["sha256"],context=c))
        result[tag]=a
    return result


def plan(seed):
    rng=random.Random(11391+seed)
    jobs=[];pairs=pairs_template()
    for epoch in range(4):
        blocks=list(range(8));rng.shuffle(blocks)
        for block in blocks:
            order=list(range(32));rng.shuffle(order)
            rows=torch.tensor([32*block+k for k in order])
            inv={i:j for j,i in enumerate(rows.tolist())}
            gp=pairs[32*block:32*(block+1)].clone()
            for k in range(32):
                if (k+epoch)%2:
                    gp[k]=gp[k].flip(0)
            pp=torch.tensor([[inv[i],inv[j]] for i,j in gp.tolist()])
            assert torch.equal(rows[pp],gp)
            jobs.append((rows,pp,gp))
    return jobs


def target_for(arm,data,source,indices,local,global_pairs,z):
    if arm=="online":
        return online(data["features"][indices],local).to(z)
    # stale is a deliberately wrong source-assignment comparator. It retrieves valid
    # *A* items using A keys and preserves an incorrect ordinal A -> B association.
    payload=source if arm=="stale" else data
    kind=CLASSICAL_TARGET if arm=="classical" else QUANTUM_TARGET
    return payload["caches"][kind].lookup(sem(payload["rows"],global_pairs),context=payload["contexts"][kind],like=z)


@torch.no_grad()
def quality(m,data):
    m.eval()
    logits=torch.cat([m(v)[0] for v in data["images"].split(64)])
    pred=logits.argmax(1)
    result=dict(count=len(pred),hits=int((pred==data["labels"]).sum()),mean_ce=float(F.cross_entropy(logits,data["labels"])),
                predictions=pred.tolist(),gold=data["labels"].tolist(),logits_sha256=tdigest(logits),
                endpoint_order_sha256=digest([r["key"] for r in data["rows"]]))
    m.train()
    return result


def fingerprint_plan(jobs):
    return digest([[i.tolist(),p.tolist(),g.tolist()] for i,p,g in jobs])


def trajectory(args,all_data,domain,arch,seed,arm,replay=False):
    started=time.perf_counter()
    torch.manual_seed(seed)
    m=Student(arch)
    init=model_digest(m)
    optim=torch.optim.Adam(m.parameters(),lr=.005)
    fit=all_data[domain+"-fit"]
    jobs=plan(seed)
    setup=time.perf_counter()-started
    trace=[]
    total_start=time.perf_counter()
    for step,(ids,p,gp) in enumerate(jobs):
        start=time.perf_counter()
        logits,z=m(fit["images"][ids])
        gold=fit["labels"][ids]
        tlogits=fit["teacher"][ids]
        ce=F.cross_entropy(logits,gold)
        kd=F.kl_div(F.log_softmax(logits/2,dim=1),F.softmax(tlogits/2,dim=1),reduction="batchmean")*4
        loss=ce+.5*kd; service_s=0.; relation=loss.new_zeros(())
        if arm!="kd":
            t0=time.perf_counter()
            tv=target_for(arm,fit,all_data["A-fit"],ids,p,gp,z)
            service_s=time.perf_counter()-t0
            sv=rbf_pairs(z,p)
            relation=F.smooth_l1_loss(sv,tv,beta=1)
            loss=loss+.1*relation
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        trace.append(dict(step=step+1,loss=float(loss.detach()),ce=float(ce.detach()),kd=float(kd.detach()),
                          relation=float(relation.detach()),target_s=service_s,update_s=time.perf_counter()-start))
    trained=time.perf_counter()-total_start
    scoring,score_s=timed(lambda:{v:quality(m,all_data[v+"-eval"]) for v in DOMAINS})
    name=f"{domain}-{arch}-{seed}-{arm}"+("-replay" if replay else "")
    output=args.out/"models"/(name+".pt");output.parent.mkdir(exist_ok=True)
    _,serialize=timed(lambda:torch.save(m.state_dict(),output))
    record=dict(code=git("rev-parse","HEAD"),dirty=git("status","--porcelain"),domain=domain,arch=arch,seed=seed,arm=arm,replay=replay,
                initial_sha256=init,final_state_sha256=model_digest(m),schedule_sha256=fingerprint_plan(jobs),training_items=1024,
                target_occurrences=0 if arm=="kd" else 1024,online_scalar_oracle_calls=1024 if arm=="online" else 0,
                cached_occurrences=1024 if arm in ("cache","classical","stale") else 0,
                source_of_relation="A ordinal negative control" if arm=="stale" else domain,model_file=output.relative_to(args.out).as_posix(),
                file_sha256=sha256(output),parameters=sum(q.numel() for q in m.parameters()),training_setup_s=setup,
                training_loop_s=trained,training_target_s=sum(v["target_s"] for v in trace),trace=trace,
                final_eval=scoring,evaluation_s=score_s,serialization_s=serialize,model_bytes=output.stat().st_size,
                peak_process_working_set_bytes=process.memory_info().peak_wset)
    save(args.out/"fits"/(name+".json"),record)
    print(name,round(trained,2),[v["hits"] for v in scoring.values()],flush=True)


def gradient_probe(data):
    torch.manual_seed(SEEDS[0])
    m=Student("D").double()
    ids,p,gp=plan(SEEDS[0])[0]
    fit=data["A-fit"]
    x=fit["images"][ids].double()
    _,z=m(x)
    tv=target_for("cache",fit,fit,ids,p,gp,z).detach()
    assert not tv.requires_grad
    v=rbf_pairs(z,p)
    loss=F.smooth_l1_loss(v,tv,beta=1)
    g=torch.autograd.grad(loss,m.embedding.weight,retain_graph=True)[0]
    i,j=p.T
    coeff=-2*v.detach()*(v.detach()-tv).clamp(-1,1)/(len(v)*z.shape[1])
    force=torch.zeros_like(z)
    contrib=coeff[:,None]*(z.detach()[i]-z.detach()[j])
    force.index_add_(0,i,contrib);force.index_add_(0,j,-contrib)
    manual=torch.autograd.grad(z,m.embedding.weight,grad_outputs=force)[0]
    direction=g/g.norm()
    def scalar(h):
        n=copy.deepcopy(m)
        with torch.no_grad():
            n.embedding.weight.add_(h*direction)
            _,u=n(x)
            return float(F.smooth_l1_loss(rbf_pairs(u,p),tv))
    fd=(scalar(1e-5)-scalar(-1e-5))/2e-5
    _,b=m(x);bad=F.smooth_l1_loss(rbf_pairs(b.detach()+0*b,p),tv)
    wrong=torch.autograd.grad(bad,m.embedding.weight)[0]
    err=float((g-manual).abs().max())
    assert err<1e-10 and abs(fd-float(g.norm()))<1e-8 and abs(fd)>1e-7 and not wrong.any()
    return dict(real_fit_seed=SEEDS[0],first_batch_pairs=len(v),parameter_gradient_norm=float(g.norm()),
                finite_difference=fd,manual_component_error=err,broken_scalar_requires_grad=bad.requires_grad,
                broken_gradient_norm=float(wrong.norm()),teacher_gradient=False)


def train(args):
    cap=read(args.out/"capture.json")
    data=loaded(args,cap)
    save(args.out/"shared-reloads.json",{k:dict(tensor_file_and_checks_s=v["shared_reload_s"],cache_reloads_s=v["cache_reload_s"]) for k,v in data.items()})
    save(args.out/"gradient.json",gradient_probe(data))
    for domain in DOMAINS:
        for ai,arch in enumerate(ARCH if domain=="A" else ("D",)):
            for si,seed in enumerate(SEEDS):
                arms=list(ARMS)+(["stale"] if domain=="B" else [])
                shift=(si+ai)%len(arms)
                for arm in arms[shift:]+arms[:shift]:
                    trajectory(args,data,domain,arch,seed,arm)
    trajectory(args,data,"A","D",SEEDS[0],"cache",replay=True)
