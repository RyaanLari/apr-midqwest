"""Synthetic causal-actor check through the portable probe's native B4 computation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace

from verify import ROOT, native, Window, reference, COEFFICIENT, EDGES
from probe import _anchor, GMATCH_COMMIT, GMATCH_HASHES

import torch
from torch.nn import functional as F

DEPENDENCY="workstreams/tensor_networks/language_strength_match/calibration.py"


def frozen_operations():
    code=subprocess.check_output(["git","show",f"{GMATCH_COMMIT}:{DEPENDENCY}"],cwd=ROOT)
    assert hashlib.sha256(code).hexdigest()==GMATCH_HASHES["calibration.py"]
    module=ModuleType("frozen_gmatch_operations")
    exec(compile(code,DEPENDENCY,"exec"),module.__dict__)
    return module


class SyntheticCausalStack(torch.nn.Module):
    def __init__(self,width):
        super().__init__()
        self.word=torch.nn.Embedding(29,width)
        self.mix=torch.nn.Linear(width,width)

    def forward(self,input_ids,attention_mask,use_cache,return_dict):
        assert bool(attention_mask.all()) and not use_cache and return_dict
        h=self.word(input_ids)
        pos=torch.arange(1,h.shape[1]+1,dtype=h.dtype)[None,:,None]
        return SimpleNamespace(last_hidden_state=self.mix(h.cumsum(1)/pos).tanh())


class SyntheticLM(torch.nn.Module):
    def __init__(self,width):
        super().__init__()
        self.transformer=SyntheticCausalStack(width)
        self.lm_head=torch.nn.Linear(width,29,bias=False)
        self.lm_head.weight=self.transformer.word.weight


def oracle(student,teacher,batch,spec):
    total=sum(w.end-w.first_target for w in batch)
    params=tuple(student.parameters())
    base=None
    for slot,w in enumerate(batch):
        ids=torch.tensor([w.ids])
        attention=torch.ones_like(ids,dtype=torch.bool)
        s=student.transformer(ids,attention,False,True).last_hidden_state[0]
        with torch.no_grad():
            t=teacher.transformer(ids,attention,False,True).last_hidden_state[0]
        incoming=range(w.first_target-w.start-1,len(w.ids)-1)
        if slot==0:
            idx=(1,3,6,7)
            assert all(i in incoming for i in idx)
            s64=s[list(idx)].detach().double().numpy()
            t64=t[list(idx)].detach().double().numpy()
            nx=reference(s64,t64,mode="native")
            rx=reference(s64,t64)
            g0=torch.zeros_like(s)
            g1=torch.zeros_like(s)
            g0[list(idx)]=torch.tensor(nx[3],dtype=s.dtype)
            g1[list(idx)]=torch.tensor(rx[3],dtype=s.dtype)
            ngrad=torch.autograd.grad(s,params,grad_outputs=g0,retain_graph=True)
            rgrad=torch.autograd.grad(s,params,grad_outputs=g1,retain_graph=True)
        x=student.lm_head(s[list(incoming)])
        y=teacher.lm_head(t[list(incoming)])
        labels=ids[0,[j+1 for j in incoming]]
        ce=F.cross_entropy(x,labels,reduction="sum")
        target=(y/2).softmax(-1)
        kd=4*(target*((y/2).log_softmax(-1)-(x/2).log_softmax(-1))).sum()
        atom=.5*(ce+kd)/total
        base=atom if base is None else base+atom
    bgrad=torch.autograd.grad(base,params)
    flat=[torch.cat([x.reshape(-1).double() for x in vg]) for vg in (bgrad,ngrad,rgrad)]
    b,n,r=flat
    return dict(ordinary_l2=float(b.norm()),native_weighted_l2=float(n.norm()),
                row_l2_weighted_l2=float(r.norm()),dot_ordinary_native=float(b@n),
                dot_ordinary_row_l2=float(b@r),dot_native_row_l2=float(n@r),
                ordinary_loss=float(base.detach()),owned_targets=total)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(209837)
    student=SyntheticLM(384).train()
    teacher=SyntheticLM(768).requires_grad_(False).eval()
    before=[p.detach().clone() for m in (student,teacher) for p in m.parameters()]
    rng=torch.random.get_rng_state()
    params=tuple(student.parameters())
    windows=(
        Window("synthetic:train:x",0,0,1,(1,6,3,4,9,14,21,0,7)),
        Window("synthetic:train:x",0,4,8,(9,14,21,0,7,1,14,24,3)),
        Window("synthetic:train:y",0,0,2,(2,3,7,4)),
        Window("synthetic:train:z",0,3,6,(5,9,8,9,12,11,7)),
    )
    spec={"head_tile_tokens":3,"n_qubits":4}
    trial=SimpleNamespace(family="trig_r1",scale=1.,temperature=2,beta=.5,relation_coefficient=COEFFICIENT)
    called=[]
    actual=_anchor(frozen_operations(),native,teacher,student,windows,spec,{"huber_delta":1.},trial,
                   0,params,lambda:called.append(True))
    expected=oracle(student,teacher,windows,spec)
    for k,r in expected.items():
        found=actual[k]
        # Tiled FP32 and the full-vocabulary oracle sum in different orders.
        relative=5e-7 if k.startswith("ordinary_") else 0.
        absolute=2e-7 if k.startswith("ordinary_") else 1e-8
        assert math.isclose(found,r,rel_tol=relative,abs_tol=absolute),(k,found,r,relative,absolute)
    assert len(called)==4 and actual["owned_targets"]==19
    assert len([p for p in actual["windows"] if "relation" in p])==1
    plan=actual["windows"][0]["relation"]["shared_plan"]
    assert plan["pairs"]==list(EDGES) and [k["offset"] for k in plan["keys"]]==[1,3,6,7]
    after=[p for m in (student,teacher) for p in m.parameters()]
    assert all(torch.equal(a,b) and b.grad is None for a,b in zip(before,after,strict=True))
    assert torch.equal(rng,torch.random.get_rng_state()) and not torch.cuda.is_initialized()
    result=dict(scope="synthetic native actor plumbing only",device="cpu",data_rows=4,optimizer_steps=0,
                full_model_or_corpus_opened=False,student_tied_weight_once=True,native_actual=actual,
                independent_untiled_oracle=expected,max_absolute_error={k:abs(actual[k]-v) for k,v in expected.items()})
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Synthetic causal B4 actor, ordinary denominator, paired live gradients and no updates passed.")


if __name__=="__main__":
    main()
