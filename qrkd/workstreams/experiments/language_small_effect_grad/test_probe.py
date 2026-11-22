"""CPU controls for the real native backward, optimizer interception and clones."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from run import module, sha, SOURCE, need
from probe import paired_probe, native_successor_displacements


def cloned_optimizer_smoke():
    p=torch.nn.Parameter(torch.tensor([1.1,-.8,.13,.01]))
    oracle=torch.nn.Parameter(p.detach().clone())
    opt=torch.optim.AdamW([p],lr=.00005,weight_decay=.01)
    clone=torch.optim.AdamW([oracle],lr=.00005,weight_decay=.01)
    g=torch.tensor([.001,-.2,.18,-.00002])
    phases={}
    for step in (0,127):
        if step:
            moments={"step":torch.tensor(127.),"exp_avg":torch.tensor([.11,-.03,.06,0.]),
                     "exp_avg_sq":torch.tensor([.002,.1,.005,.0001])}
            opt.state[p]=deepcopy(moments)
            clone.state[oracle]=deepcopy(moments)
        before=p.detach().clone()
        snapshot=deepcopy(opt.state_dict())
        actual=native_successor_displacements([p],opt,(g,),True)[0]
        oracle.grad=g.clone()
        with torch.no_grad():
            oracle.copy_(before)
        clone.step()
        expected=oracle.detach().double()-before.double()
        assert torch.equal(expected,actual)
        assert torch.equal(p,before)
        for key,value in opt.state.get(p,{}).items():
            assert torch.equal(value,snapshot["state"][0][key])
        assert native_successor_displacements([p],opt,(g,),False)==(None,)
        phases[str(step)]={"hypothetical_step":step+1,"clone_functional_vs_optimizer_fp32_bitwise":True}
    return phases


def native_smoke(native,trial_class,window_class,digest,observer,treatment,objective):
    from transformers import GPT2Config,GPT2LMHeadModel
    def toy(width):
        config=GPT2Config(vocab_size=29,n_positions=16,n_layer=1,n_embd=width,n_head=4,
                          use_cache=False,pad_token_id=0,resid_pdrop=.1,attn_pdrop=.1,embd_pdrop=.1)
        config._attn_implementation="sdpa"
        return GPT2LMHeadModel(config)
    torch.manual_seed(418934)
    teacher=toy(64).eval().requires_grad_(False)
    student=toy(32)
    windows=(window_class("test:train:a",0,0,1,(1,6,3,4,9,14,21,0,7)),
             window_class("test:train:b",1,5,9,(9,14,21,0,7,1,14,24,3)),
             window_class("test:train:c",0,0,2,(2,3,7,4)),
             window_class("test:train:d",0,3,6,(5,9,8,9,12,11,7)))
    first=windows[0]
    length=len(first.ids)
    with torch.no_grad():
        _,plan=objective.semantic_terms(native,torch.zeros(1,length,32),torch.zeros(1,length,64),first)
    reference={"owned_targets":sum(w.owned for w in windows),"pair_occurrences":4,"relation_sha256":digest(plan)}
    cfg=SimpleNamespace(eos_token_id=0)
    kd=trial_class("trial","utility","ordinary_kd",3,1109163036,2,.5,0.,1.)
    reg={"native_training":{"language":{"n_qubits":4,"logical_rows":4,"microbatch_rows":1,"head_tile_tokens":3}},
         "losses":{"huber_delta":1.,"rkd_distance_weight":1.,"rkd_angle_weight":2.}}
    opt=torch.optim.AdamW(student.parameters(),lr=.00005)
    states=observer.rng_state(torch,torch.device("cpu"))
    amp=torch.amp.GradScaler("cpu").state_dict()
    before={k:v.clone() for k,v in student.state_dict().items()}
    args=(SimpleNamespace(digest=digest),observer,native,treatment,objective,teacher,student,opt,amp,states,
          windows,cfg,reg,kd,reference)
    result=paired_probe(*args)
    allvars=result["gradient_grams"]["all_unique_parameters"]
    assert allvars["weighted_relation_l2"]>0 and allvars["ordinary_l2"]>0
    assert allvars["direct_minus_composed_l2"]/allvars["ordinary_l2"]<4e-7
    assert result["fp32_rounded_counterfactual_adamw_displacement_grams"]["all_unique_parameters"]["ordinary_l2"]>0
    assert result["ordinary_amp"]["would_apply"] and result["combined_amp"]["would_apply"]
    for mode in ("ordinary_amp","combined_amp"):
        assert result[mode]["actual_optimizer_step_calls"]==0
    # Force overflow on both objective passes without updating model or optimizer.
    with student.transformer.wte.weight.register_hook(lambda x: torch.full_like(x,float("inf"))):
        bad=paired_probe(*args)
    assert bad["gradient_grams"] is None
    assert not bad["ordinary_amp"]["would_apply"] and not bad["combined_amp"]["would_apply"]
    assert bad["ordinary_amp"]["disposable_scale_after"]["scale"]==amp["scale"]/2
    assert bad["fp32_rounded_counterfactual_adamw_displacement_grams"]["all_unique_parameters"]["combined_l2"]==0
    assert all(torch.equal(before[name],p) for name,p in student.state_dict().items())
    assert not opt.state and all(p.grad is None for p in student.parameters())
    assert observer.rng_hashes(observer.rng_state(torch,torch.device("cpu")))==observer.rng_hashes(states)
    return {"native_ce_kd_coordinate_parity_with_live_dropout":True,"same_caller_rng_and_state_after":True,
            "ordered_edges":[[0,1],[1,2],[0,1],[2,3]],"owns":reference["owned_targets"],
            "scaled_relative_direct_minus_composed":allvars["direct_minus_composed_l2"]/allvars["ordinary_l2"],
            "positive_live_auxiliary":allvars["weighted_relation_l2"]>0,"forced_amp_skip_rounded_displacement_zero":True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("native-root","objective","exact-route","route","amp-observer"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    for key in ("objective","exact_route","route","amp_observer"):
        need(sha(getattr(args,key))==SOURCE[key],"Frozen model-free test dependency differs.")
    sys.path.insert(0,str(args.native_root.resolve()/"src"))
    from qrkd import comparative_language_train as native
    from qrkd.comparative_design import Trial,digest
    from qrkd.language_training import Window
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    exact=module(args.exact_route,"historical_binder")
    treatment,objective,_=exact.bind(native,args.objective,args.route)
    observer=module(args.amp_observer,"original_amp_observer")
    print(json.dumps({"status":"passed","device":"cpu","cuda_initialized":torch.cuda.is_initialized(),
                      "toy_clone_projectors":cloned_optimizer_smoke(),"tiny_native":{
                          **native_smoke(native,Trial,Window,digest,observer,treatment,objective)},
                      "scientific_optimizer_updates":0,"development_evaluations":0},indent=2))


if __name__=="__main__":
    main()
