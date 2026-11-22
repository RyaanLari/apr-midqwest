"""Fit-only native actor and portable CPU entry point for fixed W2-L2-R1 strength."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

COEFFICIENT=.025
EDGES=((0,1),(1,2),(0,1),(2,3))

GMATCH_COMMIT="9be0003"
GMATCH_HASHES={
    "run.py":"cc32afbd551602798fc33126d4d420524e50085950e403b4f34a6453f2b510bc",
    "calibration.py":"92ca32824768244d2860e6af52c583d344449c4b1c2e367518f5d3eb6d05e56f"}
GATE=(.01,.10)


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def gate(rows):
    need(len(rows)==4 and [r["anchor_index"] for r in rows]==[0,1,2,3],"Missing or reordered registered B4 anchors.")
    ratios=[]
    for row in rows:
        base,native,candidate=(row[k] for k in ("ordinary_l2","native_weighted_l2","row_l2_weighted_l2"))
        need(all(math.isfinite(x) and x>0 for x in (base,native,candidate)),"Zero or nonfinite full parameter norm.")
        need(row["identity_verified"] and row["scalars_finite"],"Semantic check or scalar finiteness failed.")
        ratio=candidate/base
        need(math.isfinite(ratio),"Nonfinite relative gradient norm.")
        ratios.append(ratio)
    middle=statistics.median(ratios)
    return {"lower":GATE[0],"upper":GATE[1],"four_row_l2_to_base_ratios":ratios,"median_row_l2_to_base":middle,
            "inside_registered_band":GATE[0]<=middle<=GATE[1],"fixed_coefficient":COEFFICIENT}


def _anchor(gmatch,native,teacher,student,batch,spec,defs,trial,pad_id,params,guard):
    import torch
    from objective import semantic_terms

    device=params[0].device
    numerical_scale=65536. if device.type=="cuda" else 1.
    target_count=sum(w.owned for w in batch)
    accum=[None]*len(params)
    g_native=g_row=None
    logs=[]
    ce_sum=kd_sum=0.
    for i,window in enumerate(batch):
        if guard:
            guard()
        ids,attention,mask=native.collate((window,),pad_id,device)
        expected=[window.first_target<=window.start+k+1<window.end for k in range(len(window.ids)-1)]
        need(ids[0].tolist()==list(window.ids) and bool(attention.all()) and mask[0].tolist()==expected,
             "Native B1 IDs, attention or owned predictor mask changed.")
        with native._autocast(device):
            hs=native._hidden(student,ids,attention)
            with torch.no_grad():
                ht=native._hidden(teacher,ids,attention)
        need(hs.requires_grad and not ht.requires_grad,"Gradient role boundary changed.")
        traced={"window":gmatch.roster([window])[0],"owned":window.owned,"student_hidden_dtype":str(hs.dtype),
                "teacher_hidden_dtype":str(ht.dtype),"mask_sha256":
                gmatch.digest({"ids":ids.tolist(),"attention":attention.tolist(),"owned_mask":mask.tolist()})}
        if i==0:
            r0,p0=native._semantic_terms(hs,ht,window,trial,spec,defs,{})
            r1,p1=semantic_terms(native,hs,ht,window)
            positions=tuple(native._eligible_positions(window))
            expected_edges=[(i,j) for i,j in EDGES if j<len(positions)]
            need(expected_edges and p0==p1 and p1["pairs"]==expected_edges and all(expected[j] for j in positions),
                 "Sparse row pair support or native key map differs.")
            tokens=[(window.document_id,window.start+j,window.ids[j]) for j in positions]
            need([(k["document_id"],k["offset"],k["token_id"]) for k in p1["keys"]]==tokens,
                 "Predictor token identities changed.")
            need(set(r0)==set(r1)=={"relation"},"Missing native or row-L2 mean Huber.")
            g_native=gmatch._gradients(torch,COEFFICIENT*r0["relation"],params,numerical_scale,True)
            g_row=gmatch._gradients(torch,COEFFICIENT*r1["relation"],params,numerical_scale,True)
            traced["relation"]={"shared_plan":p1,"native_raw_huber":float(r0["relation"].detach()),
                                "row_l2_raw_huber":float(r1["relation"].detach())}
        ce,kd=native.tiled_token_sums(student,teacher,hs,ht,ids,mask,tile=spec["head_tile_tokens"],temperature=2,kd=True)
        grads=gmatch._gradients(torch,(ce*.5+kd*.5)/target_count,params,numerical_scale,False)
        gmatch._add(accum,grads,1.)
        ce_sum+=float(ce.detach())
        kd_sum+=float(kd.detach())
        logs.append(traced)
        del hs,ht,grads,ce,kd
    need(g_native is not None and g_row is not None,"Missing first-row unscaled relation gradient.")
    gram=gmatch.geometry_from_gradients(accum,g_native,g_row)
    rows={"ordinary_l2":gram["ordinary_l2"],"native_weighted_l2":gram["sparse_l2"],
          "row_l2_weighted_l2":gram["covered_l2"],"dot_ordinary_native":gram["dot_ordinary_sparse"],
          "dot_ordinary_row_l2":gram["dot_ordinary_covered"],"dot_native_row_l2":gram["dot_sparse_covered"],
          "cosine_ordinary_native":gram["cos_ordinary_sparse"],"cosine_ordinary_row_l2":gram["cos_ordinary_covered"],
          "cosine_native_row_l2":gram["cos_sparse_covered"]}
    needed=(ce_sum,kd_sum,*rows.values())
    need(all(math.isfinite(x) for x in needed),"Fit objective or Gram statistic is nonfinite.")
    return {**rows,"native_to_ordinary":rows["native_weighted_l2"]/rows["ordinary_l2"],
            "row_l2_to_ordinary":rows["row_l2_weighted_l2"]/rows["ordinary_l2"],
            "identity_verified":True,"scalars_finite":True,"owned_targets":target_count,"ce_sum":ce_sum,
            "temperature_scaled_kl_sum":kd_sum,"ordinary_loss":(.5*ce_sum+.5*kd_sum)/target_count,
            "none_gradient_tensors":{"ordinary":sum(g is None for g in accum),"native":sum(g is None for g in g_native),
                                      "row_l2":sum(g is None for g in g_row)},"windows":logs}


def calibrate_loaded(gmatch,base,native,teacher,student,batches,spec,definitions,pad_id,*,guard=None,on_anchor=None):
    """Use frozen GMATCH guards for identity and precision with three independent live VJPs."""
    import torch

    begin=time.perf_counter()
    need(len(batches)==127 and sum(w.owned for b in batches for w in b)==32976 and
         gmatch.digest([gmatch.roster(b) for b in batches])==gmatch.TAPE,
         "Expected the full immutable seed-209837 training tape.")
    selected=batches[:4]
    need(tuple(gmatch.digest(gmatch.roster(b)) for b in selected)==gmatch.ANCHOR_HASHES,
         "Registered first-four B4 hashes differ.")
    need(tuple(sum(w.owned for w in b) for b in selected)==gmatch.OWNED,"Registered target counts differ.")
    need((spec["logical_rows"],spec["microbatch_rows"],spec["n_qubits"],spec["dropout"],
          definitions["huber_delta"])==(4,1,4,0,1),"Registered native shape or dropout changed.")
    params=tuple(p for p in student.parameters() if p.requires_grad)
    need(len(params)==76 and sum(p.numel() for p in params)==30339456 and len({id(p) for p in params})==76,
         "Need the exact unique student parameter roster.")
    need(student.training and not teacher.training and all(not p.requires_grad for p in teacher.parameters()),
         "Require live initial student and detached eval teacher.")
    need(all(p.grad is None for p in (*params,*teacher.parameters())),"Actor has a pre-existing parameter gradient.")
    device=params[0].device
    need(device.type in ("cpu","cuda") and all(p.dtype==torch.float32 and p.device==device for p in params),
         "Changed master weight precision or device.")
    tdtype=torch.float16 if device.type=="cuda" else torch.float32
    need(all(p.dtype==tdtype and p.device==device for p in teacher.parameters()),"Changed teacher precision or device.")
    need(base.model_digest(student)==gmatch.INIT,"Initial student checksum mismatch.")
    teacher_hash=base.model_digest(teacher)
    expected_teacher=(gmatch.GPU_TEACHER if device.type=="cuda" else
                      "60cf43970898870a23f76aaf30123b578c8deb012f8ba74cab5848eabdb080f2")
    need(teacher_hash==expected_teacher,"Pinned teacher tensor checksum mismatch.")
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
    trial=SimpleNamespace(family="trig_r1",scale=1.,temperature=2,beta=.5,relation_coefficient=COEFFICIENT)
    result=[]
    with torch.enable_grad(),torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(gmatch.DROPOUT_SEED)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(gmatch.DROPOUT_SEED)
        for i,b in enumerate(selected):
            row=_anchor(gmatch,native,teacher,student,b,spec,definitions,trial,pad_id,params,guard)
            row.update(anchor_index=i,roster_sha256=gmatch.ANCHOR_HASHES[i])
            if on_anchor:
                on_anchor(json.loads(json.dumps(row,allow_nan=False)))
            result.append(row)
    need(base.model_digest(student)==gmatch.INIT and base.model_digest(teacher)==teacher_hash,
         "Probe unexpectedly mutated model tensors.")
    need(all(p.grad is None for p in (*params,*teacher.parameters())),"Probe unexpectedly changed .grad.")
    return {"scope":"fit-only initial full unique parameter gradients", "decision":gate(result),"anchors":result,
            "seed":gmatch.SEED,"fit_tape_sha256":gmatch.TAPE,"initialization_sha256":gmatch.INIT,
            "teacher_tensor_sha256":teacher_hash,"device":str(device),"parameter_dtype":"float32",
            "teacher_dtype":str(tdtype),"isolated_numerical_scale":65536. if devices else 1.,
            "gradients":"unscaled CPU FP32 vectors with unique tied parameters and FP64 Gram reductions",
            "wall_seconds":time.perf_counter()-begin,"model_updates":0,"development_scores":0}


def load_gmatch(root):
    for f,h in GMATCH_HASHES.items():
        data=(root/f).read_bytes().replace(b"\r\n",b"\n")
        need(hashlib.sha256(data).hexdigest()==h,f"Exact GMATCH dependency differs: {f}")
    sys.path.insert(0,str(root))
    runner=importlib.import_module("run")
    ops=importlib.import_module("calibration")
    for mod in (runner,ops):
        need(Path(mod.__file__).resolve().is_relative_to(root),"GMATCH module imported from the wrong source tree.")
    return runner,ops


def write(path,value):
    with path.open("x",encoding="utf-8") as f:
        f.write(json.dumps(value,indent=2,allow_nan=False)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("native-root","gmatch-root","input-root","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--input-only",action="store_true")
    p.add_argument("--cpu-core",type=int)
    p.add_argument("--spec-source",type=Path,
                   help="Use a separate pinned SPEC-002 source when the P1 fit ledger omits its model-loading manifest.")
    args=p.parse_args()
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[var]="1"
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    import psutil
    import torch
    proc=psutil.Process()
    if args.cpu_core is not None:
        proc.cpu_affinity([args.cpu_core])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=False)
    start=datetime.now(timezone.utc).isoformat()
    try:
        gmatch_runner,gmatch_ops=load_gmatch(args.gmatch_root.resolve())
        native_root=args.native_root.resolve()
        base,native=gmatch_runner.load_native(native_root)
        reg,model,ledger,tape,inputs=gmatch_runner.train_inputs(base,native,args.input_root.resolve(),native_root)
        inputs.update(started_utc=start,cpu_affinity=proc.cpu_affinity(),gmatch_lf_sha256=GMATCH_HASHES,
                      probe_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                      objective_lf_sha256=hashlib.sha256(Path(__file__).with_name("objective.py").read_bytes()
                                                         .replace(b"\r\n",b"\n")).hexdigest())
        write(args.output/"inputs.json",inputs)
        if args.input_only:
            print("Exact fit identity verified; no model loaded.")
            return
        need(gmatch_runner.file_hash(model/"model.safetensors")==gmatch_runner.CHECKPOINT,
             "Pinned public teacher archive changed.")
        # A fit-only compact P1 ledger may omit the source manifest required to bind the model.
        spec_source=args.spec_source.resolve() if args.spec_source else ledger
        need((spec_source/"manifest.json").is_file(),"Pass the complete P1 source or a pinned --spec-source.")
        teacher,_,origin,cfg,device=base.model_inputs(SimpleNamespace(device="cpu"),model,spec_source,reg)
        student=base.initialized_student(reg["study_id"],gmatch_ops.SEED,cfg,device).train()
        result=calibrate_loaded(gmatch_ops,base,native,teacher,student,tape,reg["native_training"]["language"],
                                reg["losses"],cfg.eos_token_id,
                                on_anchor=lambda row: write(args.output/f"anchor-{row['anchor_index']:02d}.json",row))
        write(args.output/"calibration.json",{**result,"source":origin,"device_binding":"CPU-only diagnostic"})
        print(json.dumps(result["decision"]))
    except BaseException as error:
        write(args.output/"failure.json",{"class":type(error).__name__,"reason":str(error)})
        raise


if __name__=="__main__":
    main()
