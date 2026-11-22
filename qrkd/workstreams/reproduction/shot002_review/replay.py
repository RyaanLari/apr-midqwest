"""Independent optimizer loop over the fixed public workload and producer's frozen conditional sampler."""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

PIN="635839e80876ccd276033a3e0acfc60fd5562b3f"
ROOT=Path(__file__).resolve().parents[3]


def write(path,value):
    path.write_bytes((json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode())


def snap(out):
    tree=out/"source"
    parts=["src/qrkd","scripts/run_approximation_trials.py","configs/experiments/apx002_p1.json",
           "research/evidence/vision-verified/MNIST.json","workstreams/experiments/shot002/run.py",
           "configs/experiments/shot002_t1.json","research/protocols/SHOT-002-T1.md"]
    contents=subprocess.check_output(["git","archive","--format=zip",PIN,*parts],cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(contents)) as inp:
        for entry in inp.infolist():
            p=tree/entry.filename
            if entry.is_dir():
                continue
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(inp.read(entry))
    source=tree/"workstreams/experiments/shot002/run.py"
    spec=importlib.util.spec_from_file_location("producer_shot002",source)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def optimizer_loop(work, module, domain, law, q, out):
    import torch
    from qrkd.training import model_digest
    from qrkd import dense, sampled_training as sampled
    import numpy as np
    seed=104759
    model, opt=work.initialize(seed)
    tape, meta=work.schedule(seed)
    first, history={},[]
    initial=model_digest(model)
    sampler=None if law=="exact" else sampled.Sampler(q,law)
    for idx,entry in enumerate(tape):
        model.train()
        opt.zero_grad(set_to_none=True)
        base,raw,student,teacher,pairs,_=work.batch(model,entry)
        if sampler is None:
            spec=dense.KernelSpec(4,1,"first_wire_hs")
            predicted=dense.pair_values(student,pairs,spec).values
            target=dense.pair_values(teacher.detach(),pairs,spec).values
            rel=torch.nn.functional.huber_loss(predicted,target,delta=1.)
            count={}
        else:
            inputs=("SHOT002",domain,"primary",seed,idx,q)
            rel,count=sampler.forward(student,teacher.detach(),pairs,
                key=(work.info["teacher_tensor"],meta["hash"],idx),
                student_seed=sampled.make_seed(*inputs,"student"),teacher_seed=sampled.make_seed(*inputs,"teacher"))
        objective=base+.025*rel
        if idx==0:
            native=torch.autograd.grad(rel,raw,retain_graph=True)[0]
            before=torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        objective.backward()
        if idx==0:
            grad=torch.cat([p.grad.detach().flatten().clone() for p in model.parameters()])
            if not torch.isfinite(grad).all() or native.norm()==0:
                raise ArithmeticError("Missing first gradient")
        opt.step()
        if idx==0:
            update=torch.cat([p.detach().flatten() for p in model.parameters()])-before
            torch.save({"parameter":grad,"update":update,"native":native.detach()},out/f"{domain}-{law}-first.pt")
        rows=torch.unique(pairs).numel()
        twin=bool((pairs[:,0]==pairs[:,1]).any())
        expected=[3*rows*(10+int(twin)),3*rows*(1+int(twin))] if sampler else [0,0]
        if [count.get("student_settings",0),count.get("teacher_settings",0)]!=expected:
            raise ArithmeticError("Per-trajectory setting count differs")
        history.append([float(base.detach()),float(rel.detach()),float(objective.detach()),*expected])
    state_steps={int(v["step"].item()) for v in opt.state.values()}
    assert state_steps=={len(tape)}
    label=law if law=="exact" else f"{law}_{q}"
    result={"domain":domain,"arm":label,"seed":seed,"initial":initial,"end_model_sha256":model_digest(model),
            "tape":meta["hash"],"teacher":work.info["teacher_tensor"],"steps":len(tape),"history":history,
            "development":work.evaluate(model),"archive_optimizer_steps":sorted(state_steps)}
    write(out/f"{domain}-{label}.json",result)
    print(domain,label,len(tape),result["end_model_sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="1"
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",USE_TF="0",USE_FLAX="0",HF_HUB_OFFLINE="1")
    import psutil
    psutil.Process().cpu_affinity([0])
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    module=snap(a.out)
    apx=module.apx_workloads()
    for domain, cls, quota in (("mnist",apx.Vision,1024),("wikitext",apx.Language,16384)):
        work=cls(a.canonical,a.out)
        for law in ("exact","physical","gaussian"):
            optimizer_loop(work,module,domain,law,quota,a.out)
