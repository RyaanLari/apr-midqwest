"""Check sparse plan hashes using the native semantic extractor and exercise live-state mismatch controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from tape import HERE, native_sources,write


def synthetic(base,torch):
    from restore import compare,student_sha
    model=torch.nn.Linear(4,2)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5)
    scaler=torch.amp.GradScaler("cpu",enabled=True)
    for p in model.parameters():
        opt.state[p]={"step":torch.tensor(127.),"exp_avg":torch.full_like(p,.013),"exp_avg_sq":torch.full_like(p,.021)}
    cpu=torch.get_rng_state();fake_cuda=torch.arange(16,dtype=torch.uint8)
    orig={"student":deepcopy(model.state_dict()),"optimizer":deepcopy(opt.state_dict()),"amp":deepcopy(scaler.state_dict()),
          "cpu_rng":cpu.clone(),"cuda_rng":fake_cuda.clone()}
    saved_sha=student_sha(orig["student"])
    assert saved_sha==base.model_digest(model)
    def restored():
        m=torch.nn.Linear(4,2);m.load_state_dict(orig["student"])
        o=torch.optim.AdamW(m.parameters(),lr=5e-5);o.load_state_dict(deepcopy(orig["optimizer"]))
        s=torch.amp.GradScaler("cpu",enabled=True);s.load_state_dict(deepcopy(orig["amp"]))
        return m,o,s,orig["cpu_rng"].clone(),orig["cuda_rng"].clone()
    a=restored();b=restored()
    assert compare(orig,*a)==compare(orig,*b)
    corrections=("model","exp_avg","exp_avg_sq","step","group_lr","amp","cpu_rng","cuda_rng","existing_grad","optimizer_order")
    for kind in corrections:
        m,o,s,rng,cr=restored()
        param=next(m.parameters());slot=o.state[param]
        if kind=="model":
            with torch.no_grad():param.flatten()[0].add_(.125)
        elif kind in ("exp_avg","exp_avg_sq"):slot[kind].flatten()[0].add_(.125)
        elif kind=="step":slot["step"].add_(1)
        elif kind=="group_lr":o.param_groups[0]["lr"]=.02
        elif kind=="amp":
            changed=s.state_dict();changed["scale"]/=2;s.load_state_dict(changed)
        elif kind=="cpu_rng":rng[0]^=3
        elif kind=="cuda_rng":cr[0]^=4
        elif kind=="existing_grad":param.grad=torch.ones_like(param)
        else:o.param_groups[0]["params"].reverse()
        try:compare(orig,m,o,s,rng,cr)
        except ValueError:continue
        raise AssertionError(f"Silent {kind} defect")
    return {"identical_separate_branches":True,"equal_native_student_digest":saved_sha,"rejected_mismatches":list(corrections),
            "teacher_student_model_forwards":0,"optimizer_steps":0,"cuda_rng_type":"synthetic 16-byte fixture"}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--native-root",required=True,type=Path)
    p.add_argument("--input-root",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--cpu",type=int,default=6);a=p.parse_args()
    import psutil
    psutil.Process().cpu_affinity([a.cpu])
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(16375)
    from tokenizers import Tokenizer
    base,native=native_sources(a.native_root.resolve())
    w=json.loads((HERE/"full-suffix.json").read_bytes());reg=json.loads((a.native_root/"configs/experiments/base002_registration.json").read_bytes())
    tok=Tokenizer.from_file(str(a.input_root/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"))
    docs,_,_=base.load_lane(a.input_root/"proto001-wikitext-articles-v2","train",tok,vocab=50257)
    ref=deepcopy(reg);ref["native_training"]["language"]["owned_train_token_floor"]=65755
    batches,_=base.schedule_for(docs,ref,209837)
    trial=SimpleNamespace(family="trig_r1",scale=1.,temperature=2.,beta=.5,relation_coefficient=4.)
    empty=[]; count=0
    for b,rec in zip(batches[127:],w["rows"],strict=True):
        win=b[0]
        # No model or learned features enter the identity of the semantic plan.
        with torch.no_grad():
            terms,plan=native._semantic_terms(torch.zeros(1,len(win.ids),64),torch.zeros(1,len(win.ids),96),win,trial,
                                               reg["native_training"]["language"],reg["losses"],{})
        assert rec["relation_sha256"]==base.digest(plan) and len(plan["pairs"])==rec["pair_occurrences"]
        assert bool(terms)==bool(plan["pairs"])
        if not terms:empty.append(rec["step"])
        count+=len(plan["pairs"])
    assert len(w["rows"])==127 and count==504 and empty==[164]
    result={"all_native_semantic_plan_hashes_equal":127,"native_identity_feature_fixture":"deterministic zero rows; no model",
            "native_ordered_nonempty_pair_occurrences":count,"native_empty_relation_steps":empty,
            "independent_synthetic_restoration":synthetic(base,torch),"torch":torch.__version__,"cuda_initialized":torch.cuda.is_initialized()}
    assert not a.output.exists() and not result["cuda_initialized"]
    write(a.output,result)
    print(json.dumps(result))


if __name__=="__main__":
    main()
