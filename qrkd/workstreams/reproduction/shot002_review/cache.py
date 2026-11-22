"""Intervene on the first registered repeated MNIST batch; verify live/stale native VJP and cache identity."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import torch
from replay import snap,write


def test(out,canonical):
    src=out/"cache-src";src.mkdir(exist_ok=True)
    m=snap(src); work=m.apx_workloads().Vision(canonical,src)
    from qrkd import sampled_training as s
    seed=104759;q=65536
    tape,ledger=m.plan(work,seed,4)
    records={}
    for mode,arm in (("none","cold_cache_tape"),("target","target_cache"),("both","both_stale")):
        model,opt=work.initialize(seed);sampler=s.Sampler(q,"physical",mode)
        results=[];teacher_key=None;g0=None;theta0=None
        for i in range(4):
            base,raw,student,teacher,pairs,_=work.batch(model,tape[i])
            tk=hashlib.sha256(teacher.detach().numpy().tobytes()+pairs.numpy().tobytes()).hexdigest()
            if i and tk!=teacher_key: raise ValueError("Teacher changed in a repeat block")
            teacher_key=tk
            key=(work.info["teacher_tensor"],ledger["hash"],0)
            angles=s.grouped_angles(student)
            rel,cost=sampler.forward(student,teacher.detach(),pairs,key=key,
                student_seed=s.make_seed("SHOT002","mnist","cache",seed,i,q,"student"),
                teacher_seed=s.make_seed("SHOT002","mnist","cache",seed,i,q,"teacher"))
            g=torch.autograd.grad(rel,raw,retain_graph=True)[0]
            if i==0: g0=g.clone();theta0=angles.detach().clone()
            if mode=="both" and i and not torch.equal(g0,g):
                raise ValueError("Stale cached cotangent moved at the repeated semantic rows")
            loss=base+.025*rel
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            results.append(dict(base=float(base.detach()),relation=float(rel.detach()),objective=float(loss.detach()),
                 native_grad_change=float((g-g0).norm()),angle_change=float((angles.detach()-theta0).norm()),
                 teacher_key=tk,**cost))
        if mode in ("target","both"):
            new_key=(*key,"different-ordered-view")
            source=work.batch(model,tape[0])
            _,fresh=sampler.forward(source[2],source[3].detach(),source[4],key=new_key,student_seed=131,teacher_seed=59)
            assert fresh["reuse"]=="cold" and fresh["student_settings"]>0 and fresh["teacher_settings"]>0
        records[arm]=results
    assert all(records[a][0]["relation"]==records["cold_cache_tape"][0]["relation"] for a in records)
    assert all(r["angle_change"]>0 and r["native_grad_change"]==0 for r in records["both_stale"][1:])
    assert all(r["native_grad_change"]>0 for r in records["target_cache"][1:])
    write(out/"actual-cache-block.json",records)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--canonical",type=Path,required=True)
    a=p.parse_args()
    import psutil
    psutil.Process().cpu_affinity([0]);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    test(a.out,a.canonical)
