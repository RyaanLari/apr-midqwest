"""Read-only C01 calibration and CPU fit-hidden extraction with explicit analytic Jacobians."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[name]="1"
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0",USE_FLAX="0",TOKENIZERS_PARALLELISM="false")
import psutil
psutil.Process().cpu_affinity([6])
clock=time.perf_counter()
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"scripts"))
from run_comparative_language import initialized_student
from qrkd import dense
from qrkd.comparative_design import digest
from qrkd.comparative_relations import prepare_rows
from qrkd.features import TokenKey,token_features
from qrkd.training import model_digest
from qrkd.language_eval import canonical_text

RUNNER="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
read=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()


def blob(name):
    return subprocess.check_output(["git","show",RUNNER+":"+name],cwd=ROOT)


def analytic(raw,pairs,scale):
    # All sums are explicit, independent of the Torch feature adapter and autograd.
    n,width=raw.shape
    b=width//32
    coefficient=scale/(b*math.sqrt(32))
    wire=np.array([(i//b)%4 for i in range(width)])
    theta=np.array([[math.fsum(row[wire==q])*coefficient for q in range(4)] for row in raw])
    values=[]
    derivatives=np.zeros((len(pairs),n,width))
    for k,(i,j) in enumerate(pairs):
        diff=theta[i]-theta[j]
        factors=np.cos(diff/2)**2
        values.append(math.prod(factors))
        for q in range(4):
            dx=-.5*math.sin(diff[q])*math.prod(factors[t] for t in range(4) if t!=q)*coefficient
            derivatives[k,i,wire==q]+=dx
            derivatives[k,j,wire==q]-=dx
    return np.array(values),derivatives


def actual(raw,keys,pairs,scale,dtype):
    a=raw.to(dtype).detach().requires_grad_()
    b=token_features(a[None], [keys],layer="final ln_f").values
    vals=dense.pair_values(prepare_rows(b,scale),pairs,dense.KernelSpec(4,1,"fidelity")).values
    return a,vals


def main():
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("gpu_receipts",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    f=args.gpu_receipts/"language-calibration"
    frozen=read(f/"frozen-inputs.json")
    calibration=read(f/"training-only-calibration.json")
    identity=read(args.gpu_receipts/"language-c01/study-identity.json")
    setup=args.gpu_receipts/"language-c01/trial/trial__development__dense_fidelity_r1__s0__104729/setup.json"
    reg=json.loads(blob("configs/experiments/base002_registration.json"))
    spec=reg["native_training"]["language"]
    assert frozen["source_commit"]==RUNNER and digest(reg)==frozen["registration_sha256"]
    assert sha((f/"training-only-calibration.json").read_bytes())==identity["calibration_sha256"]
    assert spec["n_qubits"]==4 and spec["dropout"]==0
    base=args.canonical/"artifacts"
    model_dir=base/"spec002-gpt2-checkpoint-20261122T050508Z/model"
    source=base/"proto001-wikitext-articles-v2/wikitext2.train.jsonl"
    tok_path=model_dir/"tokenizer.json"
    assert sha(tok_path.read_bytes())==calibration["source"]["tokenizer_sha256"]
    assert sha(source.read_bytes())==frozen["train"]["payload_sha256"]
    assert sha((model_dir/"model.safetensors").read_bytes())=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
    window=calibration["first_update_windows"][0]
    doc=next(x for line in source.read_bytes().splitlines() for x in [json.loads(line)] if x["document_id"]==window["document_id"])
    tokenizer=Tokenizer.from_file(str(tok_path))
    tokens=tokenizer.encode(canonical_text(doc["text"]),add_special_tokens=False).ids[window["start"]:window["end"]]
    assert digest(tokens)==window["input_token_ids_sha256"]
    plan=calibration["losses"]["relation"]
    pairs=plan["pairs"]
    assert pairs==[[0,1],[1,2],[0,1],[2,3]]
    pos=[k["offset"] for k in plan["keys"]]
    keys=[TokenKey(**k) for k in plan["keys"]]
    assert pos==[1,42,85,126] and [tokens[p] for p in pos]==[k["token_id"] for k in plan["keys"]]
    teacher=GPT2LMHeadModel.from_pretrained(model_dir,local_files_only=True,use_safetensors=True,torch_dtype=torch.float32,attn_implementation="sdpa")
    cfg=GPT2Config(vocab_size=teacher.config.vocab_size,n_positions=spec["positions"],n_layer=spec["student_layers"],
             n_embd=spec["student_width"],n_head=spec["student_heads"],use_cache=False,
             bos_token_id=teacher.config.bos_token_id,eos_token_id=teacher.config.eos_token_id,
             resid_pdrop=0,embd_pdrop=0,attn_pdrop=0)
    cfg._attn_implementation="sdpa"
    student=initialized_student(reg["study_id"],104729,cfg,torch.device("cpu"))
    start_hash=model_digest(student)
    assert start_hash==read(setup)["identity"]["initialization_sha256"]
    inputs=torch.tensor([tokens])
    def extract(model):
        model.eval().requires_grad_(False)
        with torch.no_grad():
            return model.transformer(inputs,attention_mask=torch.ones_like(inputs),use_cache=False,
                                     return_dict=True).last_hidden_state[0,pos,:].contiguous()
    start=time.perf_counter()
    hidden={role:extract(model) for role,model in (("student",student),("teacher",teacher))}
    extraction=time.perf_counter()-start
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/"fit_hidden.npz",student=hidden["student"].numpy(),teacher=hidden["teacher"].numpy())
    rows=[]
    w=np.linspace(-.7,.9,4)
    tp=torch.tensor(pairs,dtype=torch.long)
    start=time.perf_counter()
    for dtype in (torch.float64,torch.float32):
        tol=1e-11 if dtype==torch.float64 else 3e-6
        gtol=1e-11 if dtype==torch.float64 else 3e-7
        for scale in (1,2):
            computed={}
            for role,raw in hidden.items():
                features,values=actual(raw,keys,tp,scale,dtype)
                scores,jac=analytic(raw.double().numpy(),pairs,scale)
                g=torch.autograd.grad(values @ torch.tensor(w,dtype=dtype),features,retain_graph=True)[0].double().numpy()
                truth=np.einsum("p,pnd->nd",w,jac)
                ve=np.max(abs(values.detach().double().numpy()-scores)).item()
                ge=np.max(abs(g-truth)).item()
                assert ve<=tol and ge<=gtol
                rows.append(dict(dtype=str(dtype),scale=scale,role=role,scope="signed_pair_vjp",values=scores.tolist(),
                    input_vjp_max_abs=float(abs(truth).max()),max_value_error=ve,max_gradient_error=ge,value_tol=tol,gradient_tol=gtol))
                computed[role]=features,values,scores,jac
            cs,sv,sscores,sjac=computed["student"]
            ct,tv,tscores,_=computed["teacher"]
            residual=sscores-tscores
            for coefficient in (.025,.1,.4):
                loss=coefficient*torch.nn.functional.huber_loss(sv,tv.detach(),delta=1.,reduction="mean")
                gs,gt=torch.autograd.grad(loss,(cs,ct),allow_unused=True,retain_graph=True)
                assert gt is None
                expected=coefficient*np.einsum("p,pnd->nd",np.clip(residual,-1,1)/len(pairs),sjac)
                expected_loss=coefficient*float(np.mean(np.where(abs(residual)<=1,.5*residual**2,abs(residual)-.5)))
                ge=float(np.max(abs(gs.double().numpy()-expected)))
                ve=float(abs(loss.item()-expected_loss))
                assert ve<=tol and ge<=gtol and np.linalg.norm(gs.numpy())>0
                rows.append(dict(dtype=str(dtype),scale=scale,role="student",scope="weighted_huber",coefficient=coefficient,
                     value=expected_loss,input_vjp_max_abs=float(abs(expected).max()),teacher_autograd_none=True,
                     max_value_error=ve,max_gradient_error=ge,value_tol=tol,gradient_tol=gtol))
    parity_wall=time.perf_counter()-start
    assert all(param.grad is None for m in (teacher,student) for param in m.parameters())
    out=dict(producer_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip(),runner=RUNNER,source_sha256={
             str(v.name):sha(v.read_bytes()) for v in (f/"frozen-inputs.json", f/"training-only-calibration.json",setup,source,tok_path)},
             model_archive_sha256="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
             student_initial_sha256=start_hash,window=window,pairs=pairs,keys=plan["keys"],signed_weights=w.tolist(),
             native_gpu=calibration["backend_identity"],native_gpu_timing={k:calibration[k] for k in ("measured_active_wall_s","setup_wall_s","update_wall_s")},
             cpu_rows=rows,extraction_s=extraction,parity_s=parity_wall,total_wall_s=time.perf_counter()-clock,
             affinity=psutil.Process().cpu_affinity(),pid=os.getpid(),finished_utc=datetime.now(timezone.utc).isoformat(),
             hidden_sha256={k:sha(v.numpy().tobytes()) for k,v in hidden.items()},npz_sha256=sha((args.output/"fit_hidden.npz").read_bytes()),
             student_layers=student.config.n_layer,student_width=student.config.n_embd,teacher_layers=teacher.config.n_layer,teacher_width=teacher.config.n_embd,
             teacher_parameters=sum(p.numel() for p in teacher.parameters()),student_parameters=sum(p.numel() for p in student.parameters()),
             optimizer_steps=0,development_rows=0,models_with_parameter_gradient=0)
    (args.output/"evidence.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
    print("passed",len(rows),out["total_wall_s"],flush=True)


if __name__=="__main__":
    main()
