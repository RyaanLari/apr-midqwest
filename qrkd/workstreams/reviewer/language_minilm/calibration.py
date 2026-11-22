"""Rebuild the four MiniLM calibration VJPs with CPU models and a manual projected adjoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",USE_TF="0",USE_FLAX="0")

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GPT2Config,GPT2LMHeadModel

from oracle import EDGES,row_oracle

OBJECTIVE = "e064532b742d1c8538f5eb00b8d909dd7c481670:workstreams/classical_baselines/language_minilm/objective.py"
EXPECTED_PLAN = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"


def git_obj(spec):
    return subprocess.check_output(["git","show",spec])


def file_sha(path):
    with open(path,"rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def positions(window):
    lo, hi = window.first_target - window.start - 1, len(window.ids)-2
    if hi-lo+1 < 4:
        return list(range(lo,hi+1))
    pos = [1, len(window.ids)//3, 2*len(window.ids)//3, hi]
    if lo <= 1 and len(set(pos)) == 4:
        return pos
    return [lo+(hi-lo)*j//3 for j in range(4)]


def capture(model, ids):
    module = model.transformer.h[-1].attn.c_attn
    tape = []
    def record(_, inputs, outputs):
        tape.append((inputs[0],outputs))
    hook = module.register_forward_hook(record)
    try:
        hidden = model.transformer(ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
    finally:
        hook.remove()
    assert len(tape) == 1
    x,qkv = tape[0]
    direct = torch.addmm(module.bias, x.view(-1,x.shape[-1]), module.weight).view_as(qkv)
    assert torch.equal(direct,qkv)
    return hidden,qkv


def fidelity(final, pos, edges):
    bank = final[0,pos].reshape(len(pos),8,4,-1).mean(-1).sum(1)/math.sqrt(32)
    return torch.stack([torch.cos((bank[i]-bank[j])/2).square().prod() for i,j in edges])


def stats(raw, params):
    vals = {}
    for (name, _),g in zip(params,raw,strict=True):
        vals[name] = 0. if g is None else float(torch.linalg.vector_norm(g,dtype=torch.float64))
    return math.hypot(*vals.values()),vals


def compare_api(native):
    rng = np.random.default_rng(39231)
    t0 = rng.normal(size=(1,10,2304))
    s0 = rng.normal(size=(1,10,1152))
    rows = []
    for pos in ([0,2],[0,3,7],[0,3,7,9]):
        edges = tuple((i,j) for i,j in EDGES if j < len(pos))
        value,ds,q = row_oracle(s0[0,pos],t0[0,pos],edges=edges)
        for dtype in (torch.float32,torch.float64):
            t = torch.tensor(t0,dtype=dtype,requires_grad=True)
            s = torch.tensor(s0,dtype=dtype,requires_grad=True)
            loss = native.causal_qkv_relation(s,t,pos,edges)
            gs,gt = torch.autograd.grad(loss,(s,t),allow_unused=True)
            assert gt is None
            reference = np.zeros_like(s0)
            reference[0,pos]=ds
            error = float(np.max(np.abs(reference-gs.detach().numpy())))
            le = abs(value-loss.item())
            assert le < (1e-5 if dtype==torch.float32 else 1e-10)
            assert error < (1e-6 if dtype==torch.float32 else 1e-12)
            rows.append({"positions":pos,"queries":q,"dtype":str(dtype),"scalar_abs":le,"adjoint_abs":error})
    return rows


def main(root,native_root):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert subprocess.check_output(["git","-C",str(native_root),"rev-parse","HEAD"],text=True).strip()=="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
    sys.path.insert(0,str(native_root/"src"))
    from qrkd.comparative_language import load_lane,schedule_for
    from qrkd.comparative_design import digest
    from qrkd.training import model_digest
    impl = types.ModuleType("frozen_minilm_objective")
    source = git_obj(OBJECTIVE)
    exec(compile(source,OBJECTIVE,"exec"),impl.__dict__)
    tests = compare_api(impl)
    folder = root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model"
    assert file_sha(folder/"model.safetensors") == "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
    reg = json.loads((native_root/"configs/experiments/base002_registration.json").read_bytes())
    reg["native_training"]["language"]["owned_train_token_floor"] = 32976
    tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
    train, _, meta = load_lane(root/"artifacts/proto001-wikitext-articles-v2","train",tokenizer,vocab=50257)
    assert meta["payload_sha256"]=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    batches, sched = schedule_for(train,reg,209837)
    assert len(batches)==127 and sched["schedule_sha256"]==EXPECTED_PLAN
    teacher = GPT2LMHeadModel.from_pretrained(folder,local_files_only=True,use_safetensors=True,
                   torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval()
    spec = reg["native_training"]["language"]
    cfg = GPT2Config(vocab_size=50257,n_positions=spec["positions"],n_layer=6,n_embd=384,n_head=6,
                     use_cache=False,bos_token_id=50256,eos_token_id=50256,resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.)
    cfg._attn_implementation="sdpa"
    torch.manual_seed(13768155372034376328)
    student=GPT2LMHeadModel(cfg).eval()
    init=model_digest(student)
    assert init=="d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
    params=list(student.named_parameters())
    tensors=[p for _,p in params]
    assert len(params)==76 and sum(v.numel() for v in tensors)==30339456 and student.lm_head.weight is student.transformer.wte.weight
    out=[]
    for i,batch in enumerate(batches,1):
        w=batch[0]
        pos=positions(w)
        edges=tuple((x,y) for x,y in EDGES if y<len(pos))
        if not edges:
            continue
        ids=torch.tensor([w.ids],dtype=torch.long)
        with torch.no_grad():
            ht,qt=capture(teacher,ids)
        hs,qs=capture(student,ids)
        s,t=qs[0,pos].detach().double().numpy(),qt[0,pos].detach().double().numpy()
        value,ds,queries=row_oracle(s,t,edges=edges)
        external=torch.zeros_like(qs)
        external[0,pos]=torch.tensor(ds,dtype=qs.dtype)
        # Direct projected-variable adjoint through the authentic GPT-2 parameter graph.
        mg=torch.autograd.grad(qs,tensors,grad_outputs=external,allow_unused=True,retain_graph=True)
        mn,mvals=stats(mg,params)
        downstream=[n for (n,_),g in zip(params,mg) if g is None]
        assert set(downstream)=={"transformer.h.5.attn.c_proj.weight","transformer.h.5.attn.c_proj.bias",
             "transformer.h.5.ln_2.weight","transformer.h.5.ln_2.bias","transformer.h.5.mlp.c_fc.weight",
             "transformer.h.5.mlp.c_fc.bias","transformer.h.5.mlp.c_proj.weight","transformer.h.5.mlp.c_proj.bias",
             "transformer.ln_f.weight","transformer.ln_f.bias"}
        qkv=mg[[n for n,_ in params].index("transformer.h.5.attn.c_attn.weight")]
        block_norms=[torch.linalg.vector_norm(v,dtype=torch.float64).item() for v in qkv.chunk(3,dim=-1)]
        assert min(block_norms)>0 and mvals["transformer.wte.weight"]>0 and mvals["transformer.h.0.attn.c_attn.weight"]>0
        api=impl.causal_qkv_relation(qs,qt,pos,edges)
        api_adj=torch.autograd.grad(api,qs,retain_graph=True)[0]
        assert torch.isfinite(api_adj).all()
        adj_err=float((api_adj-external).abs().max())
        assert abs(api.item()-value)<1e-5 and adj_err<1e-5
        sr,tr=fidelity(hs,pos,edges),fidelity(ht.detach(),pos,edges)
        four_r1=4*.5*(sr-tr).square().mean()
        rg=torch.autograd.grad(four_r1,tensors,allow_unused=True)
        rn,rvals=stats(rg,params)
        common_dot=math.fsum(float(torch.dot(a.flatten().double(),b.flatten().double()))
                             for a,b in zip(mg,rg) if a is not None and b is not None)
        assert rn>0 and mn>0 and not any(p.grad is not None for p in teacher.parameters())
        out.append({"batch":i,"doc":w.document_id,"start":w.start,"input_ids_sha256":digest(w.ids),
          "positions":pos,"query_occurrences":queries,"raw_mini_kl":value,"native_kl":float(api.detach()),
          "max_native_vs_manual_projected_adj":adj_err,"raw_mini_param_l2":mn,"r1_times_four_param_l2":rn,
          "model_gradient_cosine":common_dot/(mn*rn),"mini_last_QKV_weight_block_l2":block_norms,
          "mini_unreachable":downstream,"mini_per_tensor_l2":mvals,"weighted_r1_per_tensor_l2":rvals})
        del mg,rg
        if len(out)==4:
            break
    assert len(out)==4 and model_digest(student)==init
    ratio=math.hypot(*(v["r1_times_four_param_l2"] for v in out))/math.hypot(*(v["raw_mini_param_l2"] for v in out))
    native=impl.joint_gradient_calibration([{"batch_one_based":v["batch"],"weighted_r1_grad_l2":v["r1_times_four_param_l2"],
                                            "raw_minilm_grad_l2":v["raw_mini_param_l2"]} for v in out])
    assert abs(ratio-native)<1e-12 and ratio>0
    return {"objective_ref":OBJECTIVE,"objective_sha256":hashlib.sha256(source).hexdigest(),"init":init,
       "schedule":EXPECTED_PLAN,"calibration_lambda_cpu_fp32":ratio,"cpu_student_fits":0,"dev_scorer_calls":0,
       "signed_api_fixture":tests,"calibration":out}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for name in ("root","native_checkout","output"):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    report=main(args.root,args.native_checkout)
    args.output.write_bytes((json.dumps(report,indent=2)+"\n").encode())
