"""Synthetic oracle and zero-update W2-MINILM1 fresh-state CPU calibration."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0",USE_FLAX="0",
                  TOKENIZERS_PARALLELISM="false")

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer
from transformers import GPT2Config,GPT2LMHeadModel

import objective

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd.comparative_design import digest,seed_for
from qrkd.comparative_language import load_lane,schedule_for
from qrkd.comparative_language_train import _hidden,_semantic_terms
from qrkd.language_training import collate
from qrkd.training import model_digest

NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
COMPILER = "70493a7"
SEED = 209837
INIT = "d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
SCHEDULE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
FIT = "07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
MODEL = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
TOKENIZER = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
R1 = SimpleNamespace(family="trig_r1",scale=1.0)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def save(path,obj):
    with path.open("x",encoding="utf-8") as f:
        f.write(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def explicit_reference(s,t,anchors,pairs):
    """Independent per-route/head/query loops and analytic full raw-QKV derivative."""
    s,t = (x.detach().double().numpy()[0] for x in (s,t))
    result = np.zeros_like(s)
    losses = []
    denom = 36*len(pairs)
    for route in range(3):
        for head in range(12):
            sl = slice(route*384+head*32,route*384+(head+1)*32)
            tl = slice(route*768+head*64,route*768+(head+1)*64)
            for aa,bb in pairs:
                q = max(anchors[aa],anchors[bb])
                support = tuple(a for a in anchors if a <= q)
                sx = np.array([math.fsum(s[q,sl]*s[k,sl])/math.sqrt(32) for k in support])
                tx = np.array([math.fsum(t[q,tl]*t[k,tl])/8 for k in support])
                sp = np.exp(sx-max(sx)); sp /= sp.sum()
                tp = np.exp(tx-max(tx)); tp /= tp.sum()
                losses.append(tp @ (np.log(tp)-np.log(sp)))
                for key,coef in zip(support,(sp-tp)/(denom*math.sqrt(32))):
                    result[q,sl] += coef*s[key,sl]
                    result[key,sl] += coef*s[q,sl]
    return math.fsum(losses)/denom,result[None]


def synthetic():
    g = torch.Generator().manual_seed(290137)
    s,t = (.3*torch.randn((1,8,n),dtype=torch.float64,generator=g) for n in (1152,2304))
    s.requires_grad_(); t.requires_grad_()
    anchors = (0,2,4,6)
    pairs = objective.NATIVE_EDGES
    target, grad = explicit_reference(s,t,anchors,pairs)
    actual = objective.causal_qkv_relation(s,t,anchors,pairs)
    gs,gt = torch.autograd.grad(actual,(s,t),allow_unused=True)
    maximum = float(np.max(abs(gs.numpy()-grad)))
    assert abs(actual.item()-target) < 1e-12 and maximum < 1e-12 and gt is None
    # First occurrence's query is position 2. Replacing its masked future keys has no effect.
    query = ((0,1),)
    before = objective.causal_qkv_relation(s,t,anchors,query)
    other_s,other_t = s.detach().clone(),t.detach().clone()
    other_s[:,3:] += 30
    other_t[:,3:] -= 25
    after = objective.causal_qkv_relation(other_s,other_t,anchors,query)
    assert torch.equal(before,after)
    (partial,) = torch.autograd.grad(before,s)
    assert torch.count_nonzero(partial[:,3:]) == 0
    same = tuple(objective.causal_qkv_relation(s,t,anchors,(pair,)).item() for pair in pairs)
    dedup = objective.causal_qkv_relation(s,t,anchors,tuple(dict.fromkeys(pairs)))
    assert abs(actual.item()-math.fsum(same)/4) < 1e-12 and abs(dedup.item()-actual.item()) > 1e-8
    assert torch.count_nonzero(gs[:,[1,3,5,7]]) == 0
    short = objective.causal_qkv_relation(s,t,anchors[:2],((0,1),(0,1)))
    assert abs(short.item()-before.item()) < 1e-12
    invalid = 0
    for args in ((s,t,(0,),()),(s,t,(0,8),query),(s,t,(2,0),query),(s,t,anchors,((1,1),))):
        try:
            objective.causal_qkv_relation(*args)
        except ValueError:
            invalid += 1
    assert invalid == 4
    return {"reference_loss":target,"actual_loss":actual.item(),"max_raw_student_qkv_vjp_error":maximum,
            "teacher_gradient":False,"future_padding_invariant":True,"unselected_raw_gradient_zero":True,
            "size_two_preserved":True,"invalid_support_refusals":invalid,
            "loss_if_duplicate_wrongly_removed":dedup.item(),"query_oracle_per_occurrence":same}


def build(ledger,model_path):
    reg_file = git("show",f"{NATIVE}:configs/experiments/base002_registration.json")
    compile_file = git("show",f"{COMPILER}:workstreams/experiments/language_utility/compiled-plan.json")
    reg,compiled = json.loads(reg_file),json.loads(compile_file)
    assert hashlib.sha256(reg_file).hexdigest() == compiled["registration_sha256"]
    assert compiled["seed"] == SEED
    for path in ("src/qrkd/language_training.py","src/qrkd/features.py",
                 "src/qrkd/comparative_language.py","src/qrkd/comparative_language_train.py"):
        assert (ROOT/path).read_bytes().replace(b"\r\n",b"\n") == git("show",f"{NATIVE}:{path}")
    assert sha(model_path/"model.safetensors") == MODEL
    assert sha(model_path/"tokenizer.json") == TOKENIZER
    assert sha(ledger/"wikitext2.train.jsonl") == FIT
    tokenizer = Tokenizer.from_file(str(model_path/"tokenizer.json"))
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    train,_,fit_meta = load_lane(ledger,"train",tokenizer,vocab=vocab)
    tape,schedule = schedule_for(train,reg,SEED)
    assert (schedule["schedule_sha256"],len(tape),schedule["owned_tokens"]) == (SCHEDULE,127,32976)
    teacher = GPT2LMHeadModel.from_pretrained(
        model_path,local_files_only=True,use_safetensors=True,trust_remote_code=False,
        attn_implementation="sdpa",torch_dtype=torch.float32,
    ).eval().requires_grad_(False)
    spec = reg["native_training"]["language"]
    config = GPT2Config(vocab_size=vocab,n_positions=spec["positions"],n_layer=spec["student_layers"],
                        n_embd=spec["student_width"],n_head=spec["student_heads"],use_cache=False,
                        bos_token_id=teacher.config.bos_token_id,eos_token_id=teacher.config.eos_token_id,
                        resid_pdrop=0,embd_pdrop=0,attn_pdrop=0)
    config._attn_implementation = "sdpa"
    torch.manual_seed(seed_for(reg["study_id"],SEED,"initialization"))
    student = GPT2LMHeadModel(config).train()
    assert model_digest(student) == INIT and student.transformer.wte.weight is student.lm_head.weight
    return reg,teacher,student,tape,schedule,{"teacher_model_sha256":MODEL,"tokenizer_sha256":TOKENIZER,
                                               "fit_payload_sha256":FIT,"fit_ledger_sha256":fit_meta["release_sha256"],
                                               "compiled_lu1_plan_source":COMPILER,"native_commit":NATIVE}


def stats(x,y,p):
    a,b,c = [],[],[]
    uneq = {"raw_minilm_unused_params":[],"weighted_r1_unused_params":[]}
    for g,h,(name,_) in zip(x,y,p):
        if g is None:
            a.append(0); uneq["weighted_r1_unused_params"].append(name)
        else:
            a.append(torch.linalg.vector_norm(g,dtype=torch.float64).item()**2)
        if h is None:
            b.append(0); uneq["raw_minilm_unused_params"].append(name)
        else:
            b.append(torch.linalg.vector_norm(h,dtype=torch.float64).item()**2)
        if g is not None and h is not None:
            c += [torch.dot(i.double(),j.double()).item() for i,j in
                  zip(g.reshape(-1).split(2**18),h.reshape(-1).split(2**18))]
    r,m = math.sqrt(math.fsum(a)),math.sqrt(math.fsum(b))
    assert r > 0 and m > 0 and math.isfinite(r) and math.isfinite(m)
    dot = math.fsum(c)
    return {"weighted_r1_grad_l2":r,"raw_minilm_grad_l2":m,
            "full_parameter_dot":dot,"gradient_cosine":dot/(r*m),**uneq}


def fit_batch(reg,teacher,student,batch):
    masks = []
    for window in batch:
        ids,attn,owned = collate((window,),student.config.eos_token_id,torch.device("cpu"))
        expected_owned = [[window.first_target-window.start <= pos+1 < len(window.ids)
                           for pos in range(ids.shape[-1]-1)]]
        assert owned.tolist() == expected_owned
        assert attn.bool().tolist() == [[pos < len(window.ids) for pos in range(ids.shape[-1])]]
        masks.append({"ownership_count":int(owned.sum()),"sha256":
                      digest({"ids":ids.tolist(),"attention":attn.tolist(),"owned_mask":owned.tolist()})})
    ids,attn,_ = collate((batch[0],),student.config.eos_token_id,torch.device("cpu"))
    with objective.capture_final_qkv(teacher) as t_capture, objective.capture_final_qkv(student) as s_capture:
        with torch.no_grad():
            ht = _hidden(teacher,ids,attn)
        hs = _hidden(student,ids,attn)
    assert len(s_capture) == len(t_capture) == 1
    anchors,pairs = objective.window_anchors_and_pairs(batch[0])
    assert attn[0,list(anchors)].bool().all()
    captured_s,captured_t = s_capture[0],t_capture[0]
    with torch.no_grad():
        independent,_ = explicit_reference(captured_s,captured_t,anchors,pairs)
    mini = objective.causal_qkv_relation(captured_s,captured_t,anchors,pairs)
    assert abs(independent-mini.item()) < 1e-5
    rel,semantic = _semantic_terms(hs,ht,batch[0],R1,reg["native_training"]["language"],reg["losses"],{})
    assert tuple(semantic["pairs"]) == pairs
    assert all(item["offset"] == batch[0].start+pos for item,pos in zip(semantic["keys"],anchors))
    native = 4*rel["relation"]
    named = tuple(student.named_parameters())
    p = tuple(v for _,v in named)
    x = torch.autograd.grad(native,p,retain_graph=True,allow_unused=True)
    y = torch.autograd.grad(mini,p,allow_unused=True)
    assert len(named) == 76 and sum(v.numel() for v in p) == 30339456
    assert all(v.grad is None for v in (*p,*teacher.parameters()))
    pools = {"student_qkv":captured_s.detach()[0,list(anchors)].numpy(),
             "teacher_qkv":captured_t.detach()[0,list(anchors)].numpy()}
    return {**stats(x,y,named),"weighted_r1_value":native.item(),"raw_minilm_value":mini.item(),
            "raw_minilm_reference_loss":independent,"valid_batch_targets":sum(m["ownership_count"] for m in masks),
            "mask_id_tape":masks,"anchor_positions":anchors,"ordered_native_edges":pairs,
            "ordered_query_occurrences":[max(i,j) for i,j in pairs],
            "causal_keys_per_query":[max(i,j)+1 for i,j in pairs],"semantic_keys":semantic["keys"],
            "full_student_tensor_count":len(named),"full_student_param_count":sum(v.numel() for v in p)},pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ledger","teacher_model","output"):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    process = psutil.Process()
    process.cpu_affinity([2])
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = perf_counter()
    start = datetime.now(timezone.utc).isoformat()
    print(f"W2-MINILM1 CPU fixture PID {process.pid}",flush=True)
    synthetic_result = synthetic()
    save(a.output/"synthetic.json",synthetic_result)
    reg,teacher,student,tape,schedule,source = build(a.ledger,a.teacher_model)
    chosen = [(i+1,batch) for i,batch in enumerate(tape) if objective.window_anchors_and_pairs(batch[0])[1]][:4]
    assert len(chosen)==4
    records = []
    for index,batch in chosen:
        case,rows = fit_batch(reg,teacher,student,batch)
        stem = f"fit-b4-{index}"
        np.savez(a.output/f"{stem}.npz",**rows)
        record = {"batch_one_based":index,"fit_tape":schedule["scheduled_windows"][index-1],**case}
        save(a.output/f"{stem}.json",record)
        records.append(record)
        print(stem,record["weighted_r1_grad_l2"],record["raw_minilm_grad_l2"],record["gradient_cosine"],flush=True)
    coeff = objective.joint_gradient_calibration(records)
    assert model_digest(student) == INIT
    rss_base = math.hypot(*(r["weighted_r1_grad_l2"] for r in records))
    rss_mini = math.hypot(*(r["raw_minilm_grad_l2"] for r in records))
    manifest = {"run":"W2-MINILM1 fit-only CPU fixture","source_commit":git("rev-parse","HEAD").decode().strip(),
                "pid":process.pid,"cpu_affinity":process.cpu_affinity(),"seed":SEED,"training":0,"dev":0,"gpu":0,
                "device":"cpu","precision":"FP32 forwards and relation; FP64 norm reductions",
                "optimizer_updates":0,"fit_schedule_sha256":SCHEDULE,"initialization_unchanged_sha256":INIT,
                "source":source,"start_utc":start,"finish_utc":datetime.now(timezone.utc).isoformat(),
                "wall_seconds":perf_counter()-begin,"torch":torch.__version__,"numpy":np.__version__,
                "calibration_lambda_cpu_diagnostic":coeff,"weighted_r1_rss":rss_base,"raw_minilm_rss":rss_mini,
                "weighted_minilm_rss":coeff*rss_mini,
                "norms_and_angles":[{k:r[k] for k in ("batch_one_based","weighted_r1_grad_l2","raw_minilm_grad_l2","gradient_cosine")}
                                    for r in records],
                "artifacts":{p.name:{"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(a.output.iterdir())}}
    save(a.output/"manifest.json",manifest)
    print("coefficient",coeff,flush=True)


if __name__ == "__main__":
    main()
