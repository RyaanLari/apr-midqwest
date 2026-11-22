"""CPU-only end-to-end probe against separate direct analytic losses on fabricated features."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import hashlib
import json
import math
import subprocess
import sys
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import comparative_language_train as native
from qrkd.comparative_design import Trial,digest
from qrkd.language_training import Window


def module(ref, path, alias, byte_sha=None):
    b=subprocess.check_output(["git","show",ref+":"+path],cwd=ROOT)
    checksum=hashlib.sha256(b).hexdigest()
    if byte_sha:
        assert checksum==byte_sha
    m=ModuleType(alias)
    m.__file__=path
    sys.modules[alias]=m
    exec(compile(b,path,"exec"),m.__dict__)
    return m,checksum


class Backbone(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.wte=nn.Embedding(11,width)
        self.projection=nn.Linear(width,width)
        self.ln_f=nn.LayerNorm(width)
    def forward(self,input_ids,attention_mask,use_cache,return_dict):
        sequence=self.wte(input_ids)
        hidden=self.ln_f(torch.tanh(self.projection(sequence)))
        return SimpleNamespace(last_hidden_state=hidden)


class TinyModel(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.transformer=Backbone(width)
        self.lm_head=nn.Linear(width,11,bias=False)
        self.lm_head.weight=self.transformer.wte.weight


def direct(student,teacher,windows):
    totals=[]
    aux=None
    for i,w in enumerate(windows):
        inp=torch.tensor(w.ids).unsqueeze(0)
        start=w.first_target-w.start-1
        rows=lambda m: m.transformer(inp,None,False,True).last_hidden_state[0]
        s,t=rows(student),rows(teacher).detach()
        logits_s=student.lm_head(s[start:-1])
        logits_t=teacher.lm_head(t[start:-1]).detach()
        target=inp[0,start+1:]
        ce=F.cross_entropy(logits_s,target,reduction="sum")
        logp,logq=F.log_softmax(logits_t/2,-1),F.log_softmax(logits_s/2,-1)
        distill=4*(logp.exp()*(logp-logq)).sum()
        totals.append((ce+distill)*.5)
        if i == 0:
            # First physical window contains seven tokens and an ordinary causal mask.
            pos=[1,2,4,5]
            left,right=[0,1,0,2],[1,2,1,3]
            def fidelity(x):
                rows=x[pos].reshape(4,32,-1).mean(-1)
                rows=rows/rows.norm(dim=1,keepdim=True).clamp_min(1e-12)
                angles=(rows[left]-rows[right]).reshape(4,8,4).sum(1)
                return (angles/2).cos().square().prod(1)
            aux=.025*.5*(fidelity(s)-fidelity(t)).square().mean()
    return sum(totals)/sum(w.owned for w in windows),aux


def run(producer):
    torch.set_num_threads(1)
    torch.manual_seed(920021)
    src="31a0eb59cbbc38afcc5d1327a93ef82d2b8d2734"
    folder="handoff/language-minilm-v1/"
    obj,_=module(src,folder+"l2-r1-pre/runner/objective.py","historic_objective","73990f8228c2e46895946956dd579f386c46deef6b40adf33a16fa1bfc4b179f")
    router,_=module(src,folder+"l2-r1-pre/gpu/runner/route.py","historic_router","ecd27f7401eb8a12625bdcaadd5946fdfd518bfad40167fa56cac58717ea61eb")
    observer,_=module(src,folder+"recovery-runner-r2/amp_observer.py","historic_obs","b7e64f59a7a7623b68ace33b457d33e85c7dde5b33a0f2d582a0d04631ac5753")
    probe,psha=module(producer,"workstreams/experiments/language_small_effect_grad/probe.py","reviewed_probe")
    teacher=TinyModel(64).requires_grad_(False).eval()
    student=TinyModel(32)
    parameters=tuple(student.parameters())
    assert len(parameters)==5
    opt=torch.optim.AdamW(parameters,lr=5e-5,weight_decay=.01)
    scale=torch.amp.GradScaler("cpu",init_scale=1024).state_dict()
    ids=[[2,4,3,8,6,5,9],[9,1,7,2,3],[1,7,6,0],[9,3,4,8,5,2]]
    windows=[Window(str(i),0,0,1 if i%2==0 else 2,tuple(row)) for i,row in enumerate(ids)]
    expected_positions=(1,2,4,5)
    w=windows[0]
    keys=[{"sample_id":f"0/0/0-{w.end}","document_id":"0","offset":i,"token_id":w.ids[i]} for i in expected_positions]
    expected=dict(owned_targets=sum(w.owned for w in windows),pair_occurrences=4,
                  relation_sha256=digest(dict(keys=keys,pairs=[[0,1],[1,2],[0,1],[2,3]],
                                              triples=[[0,1,2],[1,2,3]])))
    cfg=SimpleNamespace(eos_token_id=10)
    reg={"native_training":{"language":{"n_qubits":4,"microbatch_rows":1,"head_tile_tokens":3}},
         "losses":{"huber_delta":1,"rkd_distance_weight":1.,"rkd_angle_weight":1.}}
    trial=Trial("diagnostic","utility","ordinary_kd",3,111,2,.5,0.,1.)
    base,aux=direct(student,teacher,windows)
    gb=torch.cat([g.flatten() for g in torch.autograd.grad(base,parameters,retain_graph=True)]).double()
    ga=torch.cat([g.flatten() for g in torch.autograd.grad(aux,parameters)]).double()
    device=parameters[0].device
    caller=observer.rng_state(torch,device)
    before=[p.clone() for p in parameters]
    output=probe.paired_probe(SimpleNamespace(digest=digest),observer,native,router.native_with_row_l2(native,obj),obj,
                              teacher,student,opt,scale,caller,windows,cfg,reg,trial,expected)
    assert all(torch.equal(p,a) for p,a in zip(parameters,before)) and not opt.state
    assert all(p.grad is None for p in parameters+tuple(teacher.parameters()))
    assert observer.rng_hashes(caller)==observer.rng_hashes(observer.rng_state(torch,device))
    truth={"ordinary_l2":gb.norm().item(),"weighted_relation_l2":ga.norm().item(),
           "weighted_relation_to_ordinary":(ga.norm()/gb.norm()).item(),
           "ordinary_relation_cosine":float((gb@ga)/(gb.norm()*ga.norm()))}
    found=output["gradient_grams"]["all_unique_parameters"]
    assert all(math.isclose(found[k],v,rel_tol=2e-5,abs_tol=5e-9) for k,v in truth.items())
    assert found["direct_minus_composed_l2"]/found["ordinary_l2"]<5e-7
    assert math.isclose(float(base.detach()),output["native_ordinary"]["objective"],rel_tol=4e-7)
    assert math.isclose(float(aux.detach()),.025*output["native_combined"]["relation"]["raw_losses"]["relation"],rel_tol=3e-6)
    assert output["ordinary_amp"]["actual_optimizer_step_calls"]==output["combined_amp"]["actual_optimizer_step_calls"]==0
    assert output["ordinary_amp"]["would_apply"] and output["combined_amp"]["would_apply"]
    dis=output["fp32_rounded_counterfactual_adamw_displacement_grams"]["all_unique_parameters"]
    assert dis["ordinary_l2"]>0 and dis["combined_minus_ordinary_l2"]>=0
    return {"producer":producer,"probe_sha256":psha,"dtype":"CPU fp32 with native scaling",
            "physical_windows":4,"owned_targets":expected["owned_targets"],"pair_occurrences":4,
            "unique_tensors":len(parameters),"unique_coordinates":len(ga),"direct_loss":float(base.detach()),
            "isolated_weighted_huber":float(aux.detach()),"oracle":truth,
            "returned":{k:found[k] for k in truth},"direct_minus_composed_over_base":found["direct_minus_composed_l2"]/found["ordinary_l2"],
            "no_live_optimizer_steps":True,"source_rng_balanced":True,"model_mutations":0,"physical_cuda":False}


if __name__=="__main__":
    print(json.dumps(run(sys.argv[1]),indent=2))
