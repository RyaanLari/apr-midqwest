"""Verify boundary decisions, retained-moment AdamW and full gradient signs on tiny artificial actors."""
import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
import psutil
import torch
import torch.nn.functional as F
from transformers import GPT2Config,GPT2LMHeadModel

from probe import native_sources,write
from math_probe import gate,geometry,gradient_anchor,next_delta,summarize


def test_gate():
    def rows(r,c):
        return [{"full":{"relation_to_ordinary":x,"signed_cosine":v}} for x,v in zip(r,c)]
    fixtures=[([.01]*4,[.1,.2,.3,0],"eligible_for_separate_paired_suffix_ticket"),
              ([.10]*4,[.1,.2,.3,-.1],"eligible_for_separate_paired_suffix_ticket"),
              ([.011]*4,[.1,.2,0,0],"stop_at_fitting_only"),([.009]*4,[1]*4,"stop_at_fitting_only"),
              ([.011,0,.02,.02],[1]*4,"unassessable"),([math.nan]*4,[1]*4,"unassessable")]
    for r,c,expected in fixtures:
        assert gate(rows(r,c))["decision"]==expected
    assert gate([])["decision"]=="unassessable"
    return len(fixtures)+1


def test_adam():
    settings={"lr":5e-5,"betas":(.9,.999),"eps":1e-8,"weight_decay":.01}
    w=torch.nn.Parameter(torch.linspace(-1.1,.8,29))
    m=torch.linspace(-.1,.08,29);v=torch.linspace(.003,.13,29)
    g=torch.linspace(.32,-.21,29)
    original=w.detach().clone()
    result=next_delta(original,g,m,v,127,settings)
    opt=torch.optim.AdamW([w],**settings,foreach=False,fused=False)
    opt.state[w]={"step":torch.tensor(127.),"exp_avg":m.clone(),"exp_avg_sq":v.clone()}
    w.grad=g.clone()
    opt.step()
    ref=w.detach().double()-original.double()
    err=float((ref-result).abs().max())
    assert err==0 and int(opt.state[w]["step"])==128
    return {"max_delta_error":err,"max_reference_update":float(ref.abs().max()),"start_step":127,"end_step":128}


def test_geometry(native):
    from qrkd.language_training import Window
    def model(width):
        c=GPT2Config(vocab_size=37,n_positions=16,n_embd=width,n_head=4,n_layer=6,resid_pdrop=0,
                     embd_pdrop=0,attn_pdrop=0,use_cache=False)
        c._attn_implementation="sdpa"
        return GPT2LMHeadModel(c)
    torch.manual_seed(812810)
    s=model(64).train();t=model(96).eval().requires_grad_(False)
    named=tuple(s.named_parameters());params=tuple(v for k,v in named)
    ws=[Window("toy"+str(j),0,0,start,tuple(ids)) for j,(start,ids) in enumerate((
        (1,[2,4,6,8,1,3,5,7,9]),(1,[1,2,3,4,5]),(2,[11,6,5,4]),(2,[13,7,4])))]
    base,rel,raw=gradient_anchor(native,t,s,ws,{"n_qubits":4,"head_tile_tokens":3},{"huber_delta":1},0,named,lambda:None)
    # Fresh monolithic reference with direct logits and an explicit R1 formula.
    base_loss=0.;rr=None
    for j,w in enumerate(ws):
        ids=torch.tensor([w.ids]); mask=torch.ones_like(ids)
        student=s.transformer(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[0]
        with torch.no_grad():
            teacher=t.transformer(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[0]
        ls=s.lm_head(student[w.first_target-1:-1]);lt=t.lm_head(teacher[w.first_target-1:-1])
        ls2=(ls/2).log_softmax(-1);lt2=(lt/2).log_softmax(-1)
        term_ce=F.cross_entropy(ls,ids[0,w.first_target:],reduction="sum")
        term_kl=4*(lt2.exp()*(lt2-ls2)).sum()
        base_loss=base_loss+.5*(term_ce+term_kl)
        if j==0:
            pos=(1,3,6,7)
            def relation_features(z):
                bins=z[list(pos)].reshape(4,32,-1).mean(-1)
                return torch.stack([bins[:,q::4].sum(1)/math.sqrt(32) for q in range(4)],1)
            def K(z):
                a=relation_features(z)
                return torch.stack([((.5*(a[i]-a[k])).cos()**2).prod() for i,k in ((0,1),(1,2),(0,1),(2,3))])
            rr=4*.5*((K(student)-K(teacher))**2).mean()
    refbase=torch.autograd.grad(base_loss/sum(w.owned for w in ws),params,retain_graph=True,allow_unused=True)
    refrel=torch.autograd.grad(rr,params,allow_unused=True)
    def flat(grad):
        return torch.cat([torch.zeros_like(p).reshape(-1) if x is None else x.reshape(-1) for p,x in zip(params,grad)]).double()
    b,r,bx,rx=map(flat,(base,rel,refbase,refrel))
    e1=float((b-bx).norm()/bx.norm()); e2=float((r-rx).norm()/rx.norm())
    assert max(e1,e2)<8e-6 and all(v.grad is None for v in params)
    adam={"params":list(range(len(params))),"betas":(.9,.999),"lr":5e-5,"eps":1e-8,"weight_decay":.01}
    fake={i:{"step":torch.tensor(127.),"exp_avg":torch.full_like(p,.001),
             "exp_avg_sq":torch.full_like(p,.02)} for i,p in enumerate(params)}
    out=summarize(named,base,rel,fake,adam)
    c=float(F.cosine_similarity(bx,rx,dim=0));error=abs(out["full"]["signed_cosine"]-c)
    assert error<8e-6 and len(out["layers"])==8 and out["simulated_AdamW_step_128"]["step_difference_l2"]>0
    return {"independent_relative_l2_ordinary":e1,"independent_relative_l2_lambda4_relation":e2,"signed_cosine_abs_error":error,
            "reference_signed_cosine":c,"unique_student_tensors":len(params),"groups":len(out["layers"]),
            "synthetic_coverage":raw["owned_B1"],"synthetic_model_updates":0,"synthetic_moment_fixture":True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("native",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--cpu",type=int,default=6);a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([a.cpu])
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    _,native=native_sources(a.native.resolve())
    data={"decision_fixtures":test_gate(),"AdamW_scratch_vs_real_synthetic_optimizer":test_adam(),
          "synthetic_native_full_gradient":test_geometry(native),"real_model_reads":0,"cuda_initialized":torch.cuda.is_initialized()}
    assert not a.output.exists() and not data["cuda_initialized"]
    write(a.output,data);print(json.dumps(data))


if __name__=="__main__":
    main()
