"""Capture four score-free warmed-state Grams on the one allocated CPU-only worker."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["TOKENIZERS_PARALLELISM"]="false"

WARM={
 "probe.py":"50f95b08991faa4a962f9a8b1d671d2ed8ef97e6393785a3cae73cf3928fca3d",
 "math_probe.py":"d166d2de4273b07345b5a577d98699747832b7afb2617671e17eb91696ffe09c"}
ORIGINAL="b936eafcf8641b36e49f9c050aff987960418eb72e4b9008c64c93f1a9053c2b"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def utc():
    return datetime.now(timezone.utc).isoformat()


def pulled_vectors(torch,native,teacher,student,windows,spec,losses,pad,guard):
    """One ordinary gradient and the three unique live scalar Jacobian rows at this anchor."""
    params=tuple(student.parameters())
    ordinary=[None]*len(params)
    jac=None;meta=None
    total=sum(w.owned for w in windows)
    for i,w in enumerate(windows):
        guard()
        ids,attention,mask=native.collate([w],pad,torch.device("cpu"))
        check(ids.tolist()==[list(w.ids)] and attention.all() and mask.sum().item()==w.owned,"Incorrect causal B1")
        hs=native._hidden(student,ids,attention)
        with torch.no_grad():ht=native._hidden(teacher,ids,attention)
        check(hs.requires_grad and not ht.requires_grad and hs.dtype==ht.dtype==torch.float32,"Feature role/precision")
        ce,kd=native.tiled_token_sums(student,teacher,hs,ht,ids,mask,tile=spec["head_tile_tokens"],temperature=2,kd=True)
        if i==0:
            sb,tb,keys=native._banks(hs,ht,w)
            positions=native._eligible_positions(w)
            check(tuple(positions)==(63,84,105,126) and len(keys)==4 and all(mask[0,p] for p in positions),"Wrong warm tap positions")
            check([(x.document_id,x.offset,x.token_id) for x in keys]==[(w.document_id,w.start+p,w.ids[p]) for p in positions],
                  "Wrong endpoint/sequence correspondence")
            edge=torch.tensor([[0,1],[1,2],[2,3]],dtype=torch.long)
            def pairs(bank,role):
                z=native.relations.prepare_rows(bank.values,1.)
                return native.relations._values(z,edge,"trig_r1",{},role,losses,4)
            sv=pairs(sb,"student")
            with torch.no_grad():tv=pairs(tb,"teacher")
            check(sv.requires_grad and not tv.requires_grad,"Invalid scalar relation gradient role")
            jac=[torch.autograd.grad(v,params,retain_graph=True,allow_unused=True) for v in sv.unbind()]
            meta={"student":sv.detach().tolist(),"teacher":tv.detach().tolist(),"first_B1":w.document_id,
                  "start":w.start,"end":w.end,"positions":positions,"pair_indices":[[0,1],[1,2],[0,1],[2,3]],
                  "owned":total,"edge_multiplicity":[2,1,1]}
            del sv,tv,sb,tb
        grad=torch.autograd.grad(.5*ce/total+.5*kd/total,params,allow_unused=True)
        for k,v in enumerate(grad):
            if v is not None:
                if ordinary[k] is None:ordinary[k]=v.detach()
                else:ordinary[k].add_(v.detach())
        del grad,hs,ht,ce,kd
    return [ordinary,*jac],meta


def gram(torch,vecs):
    terms=defaultdict(list)
    for cols in zip(*vecs,strict=True):
        example=next((p for p in cols if p is not None),None)
        if example is None:continue
        flat=[g.detach().reshape(-1) if g is not None else None for g in cols]
        for i in range(0,example.numel(),131072):
            v=[g[i:i+131072].double() if g is not None else None for g in flat]
            for a in range(4):
                for b in range(a+1):
                    if v[a] is not None and v[b] is not None:terms[a,b].append((v[a]@v[b]).item())
    return [[math.fsum(terms[max(i,j),min(i,j)]) for j in range(4)] for i in range(4)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("native-root","input-root","spec-source","warm-dir","aligned-reference","output","checkpoint"):
        parser.add_argument("--"+arg,required=True,type=Path)
    parser.add_argument("--cpu",required=True,type=int,choices=[0]);args=parser.parse_args()
    from permutations_r1 import evaluate
    import psutil
    proc=psutil.Process();proc.cpu_affinity([args.cpu])
    root=args.warm_dir.resolve()
    for f,h in WARM.items():check(sha256((root/f).read_bytes()).hexdigest()==h,"Wrong warm dependency "+f)
    check(sha256(args.aligned_reference.read_bytes()).hexdigest()==ORIGINAL,"Old identity evidence changed")
    original=json.loads(args.aligned_reference.read_bytes())
    args.native_root=args.native_root.resolve();args.input_root=args.input_root.resolve()
    args.output=args.output.resolve();args.checkpoint=args.checkpoint.resolve()
    check(not any(args.output.is_relative_to(p) for p in (args.native_root,args.input_root,args.checkpoint.parent,root)),
          "Output must be fresh and separate")
    sys.path.insert(0,str(root))
    import probe as prior
    check(Path(prior.__file__).resolve()==root/"probe.py","Unexpected binder import")
    args.output.mkdir(parents=True,exist_ok=False)
    begin=time.monotonic();start=utc()
    def guard():check(time.monotonic()-begin<150 and proc.memory_info().rss<5905580032,"Inner wall/RSS cap")
    try:
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        base,native=prior.native_sources(args.native_root)
        reg,model,batches,tape=prior.tape(base,args)
        check(tape["subset_sha256"]=="d3666a4083754a5853cc4c02b3e1084e487b4187022b7a1b1a7ec24f0fa2ca24" and
              tape["owned"]==[256,293,256,256],"Warm tapes changed")
        check(prior.digest(model/"model.safetensors")=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707","Teacher archive hash")
        args.device="cpu";teacher,_,_,cfg,_=base.model_inputs(args,model,args.spec_source,reg)
        student=base.initialized_student(reg["study_id"],209837,cfg,torch.device("cpu")).train()
        check(base.model_digest(student)==prior.INIT and all(not p.requires_grad for p in teacher.parameters()) and not teacher.training,
              "Wrong model identities")
        state,named,_,identity=prior.bind_checkpoint(args,torch,base,student)
        th=base.model_digest(teacher)
        spec=reg["native_training"]["language"]
        check((len(named),spec["dropout"],spec["microbatch_rows"],spec["logical_rows"],spec["n_qubits"],reg["losses"]["huber_delta"])==
              (76,0,1,4,4,1),"Changed native protocol")
        raw={"started_utc":start,"pid":proc.pid,"original_warm_result_sha256":ORIGINAL,"source_checkpoint":identity,
             "teacher_tensor_sha256":th,"tape_sha256":tape["subset_sha256"],"anchors":[]}
        with torch.random.fork_rng(devices=[]):
            for k,b in enumerate(batches):
                torch.set_rng_state(state["cpu_rng"])
                vectors,r=pulled_vectors(torch,native,teacher,student,b,spec,reg["losses"],cfg.eos_token_id,guard)
                r.update(gram=gram(torch,vectors),anchor_step=128+k,batch_sha256=tape["batch_sha256"][k])
                del vectors
                raw["anchors"].append(r);prior.write(args.output/f"anchor-{128+k}.json",r)
        check(base.model_digest(student)==prior.MODEL and base.model_digest(teacher)==th and prior.digest(args.checkpoint)==prior.ARCHIVE
              and not torch.cuda.is_initialized() and all(p.grad is None for p in (*student.parameters(),*teacher.parameters())),
              "Unexpected model state or device mutation")
        raw.update(ended_utc=utc(),elapsed_s=time.monotonic()-begin,affinity=proc.cpu_affinity(),model_updates=0,
                   development_scores=0,cuda_initialized=False,torch=torch.__version__)
        prior.write(args.output/"gram.json",raw)
        result=evaluate(raw,original)
        prior.write(args.output/"permutation.json",result)
        print(json.dumps({k:v for k,v in result.items() if k not in ("PSD","permutations")}),flush=True)
        guard()
    except BaseException as e:
        prior.write(args.output/"failure.json",{"class":type(e).__name__,"reason":str(e),"utc":utc()})
        raise


if __name__=="__main__":
    main()
