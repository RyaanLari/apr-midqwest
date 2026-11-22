"""Fit-only synthetic challenge to the exact frozen target-bank API and the independently rebuilt map."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import struct
from types import ModuleType

import torch
import psutil
from map_check import digest,raw,WIT

HERE=Path(__file__).resolve().parent
PIN="8ec5a1e23ced17bf5953db843c5a8b3181782b06"
SRC="workstreams/tensor_networks/language_warm_permutation/target_bank.py"


def pack(x):return struct.pack("<"+"f"*len(x),*x)


def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError("Corruption passed")


def main():
    source=raw(PIN+":"+SRC);assert hashlib.sha256(source).hexdigest()=="b617002b1c548ea73e7ce821a9c9e9a3a87719a4c4cd94e751ea0f105e28325e"
    mod=ModuleType("frozen_target_bank");exec(compile(source,SRC,"exec"),mod.__dict__)
    original=json.loads(raw(WIT));frozen=mod.build_rows(original["rows"])
    canonical={"key":"W2-WARM-PERM-R1-v1","witness_sha256":mod.WITNESS_SHA,"tape_sha256":mod.TAPE_SHA,"rows":frozen}
    plan={**canonical,"plan_sha256":digest(canonical)}
    assert plan["plan_sha256"]==mod.EXPECTED_PLAN_SHA=="5366face1726e8544e5512311011948083c79bf62fce9c2bb6ba04b4d5a13519"
    want=json.loads((HERE/"map.json").read_bytes())["ordered_step_and_donor"]
    assert [[r["step"],r["donor_step"]] for r in frozen]==want
    donors=dict(want);roster={r["step"]:r for r in frozen}
    # Every value is exactly representable in FP32. Force a real identity collision without changing the map.
    fake={}
    for step,other in want:
        a=step/1024.;b=(step+1)/512.;c=(step+2)/1024.
        fake[step]=torch.tensor([] if other is None else [a,b,a,c],dtype=torch.float32)
    fake[184]=fake[128].clone()
    rng=torch.get_rng_state().clone();py_state=random.getstate()
    bank=mod.TargetBank.from_ordered(plan,fake);rec=bank.receipt();rows=rec["rows"]
    assert rec["changed_vectors"]==125 and rec["cross_article"]==111
    active=[r for r in rows if r["pair_occurrences"]]
    factual=[pack(fake[r["step"]].tolist()) for r in active]
    shifted=[pack(fake[donors[r["step"]]].tolist()) for r in active]
    assert Counter(factual)==Counter(shifted)
    assert hashlib.sha256(b"".join(factual)).hexdigest()==rec["aligned_stream_sha256"]
    assert hashlib.sha256(b"".join(shifted)).hexdigest()==rec["displaced_stream_sha256"]
    for k in range(4):assert Counter(v[k*4:k*4+4] for v in factual)==Counter(v[k*4:k*4+4] for v in shifted)
    err=0.; flips=0;differences=[]
    for row in rows:
        i=row["step"];n=row["pair_occurrences"]
        z=torch.tensor([.2,.4,.6],requires_grad=True)
        out=z[[0,1,0,2]] if n else z[:0]
        t=bank.lookup(i,row["batch_sha256"],row["relation_sha256"],like=out)
        assert t.grad_fn is None and not t.requires_grad
        if n:
            assert torch.equal(t,fake[donors[i]]) and pack(t.tolist())==pack(row["displaced_values"])
            assert struct.pack("<f",t[0].item())==struct.pack("<f",t[2].item())
            g,=torch.autograd.grad(4*torch.nn.functional.huber_loss(out,t,delta=1.),z)
            direct=torch.tensor([2.,1.,1.])*(z.detach()-t[[0,1,3]])
            true=torch.tensor([2.,1.,1.])*(z.detach()-fake[i][[0,1,3]])
            err=max(err,float((g-direct).abs().max()))
            flips+=int((torch.sign(g)!=torch.sign(true)).any())
            differences.append(float((g-true).norm()))
            t.fill_(-1.)
            # Detached return is a fresh buffer, training cannot mutate the bank.
            assert torch.equal(bank.lookup(i,row["batch_sha256"],row["relation_sha256"],like=out),fake[donors[i]])
        else:assert i==164 and t.numel()==0
    assert err==0 and max(differences)>0 and flips>0
    rr=roster[128]
    reject(lambda:bank.lookup(128,rr["batch_sha256"],roster[129]["relation_sha256"],like=torch.zeros(4)))
    reject(lambda:mod.TargetBank.from_ordered(plan,{**fake,128:fake[128].clone().requires_grad_()}))
    defective=fake[128].clone();defective[2]=.3
    reject(lambda:mod.TargetBank.from_ordered(plan,{**fake,128:defective}))
    reject(lambda:mod.TargetBank.from_ordered(plan,{s:v for s,v in fake.items() if s!=200}))
    # A source-dictionary misbinding that swaps two entire structurally valid targets needs live, keyed provenance.
    faulty={**fake,130:fake[131],131:fake[130]};wrong=mod.TargetBank.from_ordered(plan,faulty).receipt()
    assert wrong["vector_marginals_equal"] and wrong["aligned_stream_sha256"]!=rec["aligned_stream_sha256"]
    assert torch.equal(rng,torch.get_rng_state()) and random.getstate()==py_state
    return dict(source=PIN,code_sha256=hashlib.sha256(source).hexdigest(),plan_sha256=plan["plan_sha256"],
                agrees_independent_127_rows=True,synthetic_only=True,synthetic_changed=125,synthetic_collision=1,
                bitwise_role_multiset_and_all_vector_multiset=True,synthetic_gradient_max_abs=err,
                synthetic_vectors_with_signed_gradient_change=flips,synthetic_max_aux_gradient_difference=max(differences),
                checker_rejects_attached_teacher=True,checker_rejects_changed_duplicate=True,
                source_dictionary_swap_requires_provenance_check=True,
                synthetic_lookup_preserved_cpu_and_python_rng=True,training_updates=0,scoring_calls=0)


if __name__=="__main__":
    psutil.Process().cpu_affinity([1]);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    print(json.dumps(main(),sort_keys=True,indent=2))
