"""Capture real teacher outputs once and exercise semantic reuse boundaries."""
import copy

from common import *


def prepare(args):
    out=args.out;out.mkdir(exist_ok=False,parents=True)
    (data,inventory),data_s=timed(lambda:sources(args))
    (t,teacher_id),load_s=timed(lambda:teacher(args))
    p=pairs_template();study={}
    for domain in DOMAINS:
        for cohort in ("fit","eval"):
            rows=data[domain,cohort]
            values,capture_s=timed(lambda:encode(t,rows["x"]))
            logits,native=values
            prepared,adapt_s=timed(lambda:adapter(native))
            package={"rows":rows["rows"],"source_group_digest":digest([z["group"] for z in rows["rows"]]),
                     "image_tensor_sha256":tdigest(rows["x"]),"native_sha256":tdigest(native),"logit_sha256":tdigest(logits),
                     "capture_s":capture_s,"adapter_s":adapt_s,"captured_images":len(logits),"teacher_eval_batches":len(logits)//32,
                     "teacher_accuracy":float((logits.argmax(1)==rows["y"]).float().mean()),"caches":{}}
            # Data files are role-local copies of the verified original train records.
            f=out/f"{domain}-{cohort}.pt"
            _,pack_s=timed(lambda:torch.save(dict(images=rows["x"],labels=rows["y"],teacher=logits,features=prepared),f))
            package.update(data_file=f.name,data_sha256=sha256(f),shared_tensor_write_s=pack_s,shared_tensor_bytes=f.stat().st_size)
            if cohort=="fit":
                keys=[q["key"] for q in rows["rows"]]
                occurrences=sem(rows["rows"],p)
                for kind in (QUANTUM_TARGET,CLASSICAL_TARGET):
                    ctx,context_s=timed(lambda:context(rows["rows"],native,teacher_id["tensor_sha256"],domain,cohort,kind=kind))
                    cache,gen_s=timed(lambda:generate_targets(prepared,keys,occurrences,context=ctx))
                    fp=out/f"targets-{domain}-{kind}.json"
                    file_hash,write_s=timed(lambda:cache.save(fp))
                    loaded,reload_s=timed(lambda:TargetCache.load(fp,sha256=file_hash,context=ctx))
                    expected=online(prepared,p) if kind==QUANTUM_TARGET else rbf_pairs(prepared,p)
                    actual=loaded.lookup(occurrences,context=ctx,like=prepared)
                    err=float((expected-actual).abs().max())
                    assert err<1e-10
                    package["caches"][kind]=dict(context=asdict(ctx),context_s=context_s,generate_s=gen_s,write_s=write_s,
                                                 reload_s=reload_s,cold_s=context_s+gen_s+write_s+reload_s,
                                                 file=fp.name,sha256=file_hash,total_bytes=fp.stat().st_size,
                                                 value_payload_bytes=8*len(cache.entries),distinct_pairs=len(cache.entries),
                                                 online_max_abs=err,target_mean=float(actual.mean()),target_sd=float(actual.std(unbiased=False)))
                rows.update(native=native,features=prepared)
            study[domain+"-"+cohort]=package
    checks=stress(args,data,study,t,teacher_id,p)
    save(out/"capture.json",dict(protocol="EXT-006-R1",start_commit=git("rev-parse","HEAD"),dirty=git("status","--porcelain"),
                                  utc=datetime.now(timezone.utc).isoformat(),cpu=process.cpu_affinity(),teacher=teacher_id,
                                  source_s=data_s,weight_load_and_verify_s=load_s,groups=inventory,cells=study,checks=checks,
                                  torch=str(torch.__version__),numpy=np.__version__,python=sys.version,
                                  upstream_teacher_updates=24,generated_role_targets=1024,protected_partitions_opened=0))


def stress(args,data,metadata,t,teacher_id,p):
    x=data["A","fit"]; y=data["B","fit"]
    label=metadata["A-fit"]["caches"][QUANTUM_TARGET]
    ctx=TargetContext(**label["context"]);cache=TargetCache.load(args.out/label["file"],sha256=label["sha256"],context=ctx)
    rows=x["rows"]; keys=[r["key"] for r in rows]
    ps=p[:32];occ=sem(rows,ps)
    base=cache.lookup(occ,context=ctx,like=x["features"])
    rejected={}
    def reject(name,fn):
        try:
            fn()
        except (ValueError,KeyError,IndexError) as e:
            rejected[name]=type(e).__name__
            return
        raise AssertionError("stale cache accepted "+name)
    changed_ids=[r.copy() for r in rows]
    changed_ids[0]["key"]+="-changed"
    alt=context(changed_ids,x["native"],teacher_id["tensor_sha256"],"A","fit")
    reject("source_endpoint_identity",lambda:cache.lookup(occ,context=alt,like=base))
    reject("mispaired_feature_row",lambda:cache.lookup(occ,context=context(rows,x["native"].roll(1,0),ctx.teacher_sha256,"A","fit"),like=base))
    reject("adapter",lambda:cache.lookup(occ,context=replace(ctx,preprocessing="reversed-contiguous-bins"),like=base))
    reject("mutated_feature_payload",lambda:cache.lookup(occ,context=context(rows,x["native"]*1.1,ctx.teacher_sha256,"A","fit"),like=base))
    reject("different_domain_source_view",lambda:cache.lookup(sem(y["rows"],ps),context=TargetContext(**metadata["B-fit"]["caches"][QUANTUM_TARGET]["context"]),like=base))
    reject("missing_unordered_pair",lambda:cache.lookup([(keys[0],keys[65])],context=ctx,like=base))
    reject("changed_cache_digest",lambda:TargetCache.load(args.out/label["file"],sha256="0"*64,context=ctx))
    order=torch.arange(len(rows)-1,-1,-1)
    reordered=context([rows[i] for i in order],x["native"][order],ctx.teacher_sha256,"A","fit")
    assert reordered==ctx
    rev=[(b,a) for a,b in reversed(occ)]
    assert torch.equal(cache.lookup(rev,context=reordered,like=base),base.flip([0]))
    t2=copy.deepcopy(t)
    with torch.no_grad():
        t2.trunk.conv3.weight.mul_(1.25)
    t2id=model_digest(t2);assert t2id!=ctx.teacher_sha256
    reject("changed_teacher",lambda:cache.lookup(occ,context=replace(ctx,teacher_sha256=t2id),like=base))
    fixed=x["x"][:32]
    view=torch.zeros_like(fixed);view[:,:,:,2:]=fixed[:,:,:,:-2]
    def fresh(net,image,flip=False):
        _,native=encode(net,image)
        feat=adapter(native)
        if flip:
            feat=feat.roll(1,1)
        return online(feat,ps)
    diagnostic={}
    routes={"same_teacher_same_source":lambda:fresh(t,fixed),"scale_teacher_conv3_1.25":lambda:fresh(t2,fixed),
            "same_images_translated":lambda:fresh(t,view),"change_feature_bin_order":lambda:fresh(t,fixed,True),
            "other_domain_ordinal_correspondence":lambda:online(y["features"][:32],ps)}
    for name,fn in routes.items():
        v,duration=timed(fn)
        diff=v-base
        diagnostic[name]=dict(mean_absolute=float(diff.abs().mean()),max_absolute=float(diff.abs().max()),
                              rmse=float(diff.square().mean().sqrt()),regenerate_seconds=duration,
                              input_rows=32,exact_pairs=32)
    assert diagnostic["same_teacher_same_source"]["max_absolute"]<1e-10
    assert all(z["max_absolute"]>1e-10 for k,z in diagnostic.items() if k!="same_teacher_same_source")
    for name in ("A","B"):
        row=data[name,"fit"]; lab=metadata[name+"-fit"]["caches"][QUANTUM_TARGET]
        c=TargetContext(**lab["context"])
        cc=TargetCache.load(args.out/lab["file"],sha256=lab["sha256"],context=c)
        def bench(start):
            sl=slice(start,start+32)
            o=sem(row["rows"],p[sl]);local=p[sl]-start
            def full():
                _,v=encode(t,row["x"][sl]);return online(adapter(v),local)
            def cached():
                return cc.lookup(o,context=c,like=row["features"])
            def direct():
                return online(row["features"][sl],local)
            assert torch.allclose(cached(),direct(),atol=1e-10,rtol=0)
            return dict(cache=timing(cached),online=timing(direct),fresh_cnn_online=timing(full))
        metadata[name+"-fit"]["service_probes"]=[bench(i) for i in (0,32,64)]
    return dict(rejected=rejected,permutation_safe=True,student_context_excluded=True,mutated_teacher_sha256=t2id,regenerated=diagnostic)
