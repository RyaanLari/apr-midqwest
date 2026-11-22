"""Independent decoder and complete live/cached/reported tensor-state comparisons on real training windows."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import time

ROOT=Path(__file__).resolve().parents[3]
SRC=ROOT/"workstreams/quantum_extensions/language_teacher_cache"
PIN="d03b53f41e379ddaba4e7d7b8bf7d918f198edbe"
sys.path.insert(0,str(SRC))
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",USE_TF="0",USE_FLAX="0")
import psutil
psutil.Process().cpu_affinity([0])
import numpy as np
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
import bench
import cache

def write(p,x):p.write_bytes((json.dumps(x,indent=2,ensure_ascii=False)+"\n").encode())
def h(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_bytes())


def decode(path,key,shape):
    header,body=path.read_bytes().split(b"\n",1);m=json.loads(header)
    if m!={"format":"gpt2-final-hidden-v1","key":key,"payload_sha256":h(body),"shape":list(shape),
            "dtype":"<f4","bytes":len(body)} or len(body)!=4*int(np.prod(shape)):
        raise ValueError("Invalid typed payload or key")
    return torch.from_numpy(np.frombuffer(body,dtype="<f4").copy().reshape(shape))


class IndependentReader(torch.nn.Module):
    def __init__(self,source):
        super().__init__();self.source=source;self.rows=[];self.data=None
    def forward(self,input_ids,attention_mask,use_cache,return_dict):
        ids,mask,key,batch=self.data
        if use_cache or not return_dict or not torch.equal(ids,input_ids) or not torch.equal(mask,attention_mask):
            raise ValueError("Foreign model request")
        return SimpleNamespace(last_hidden_state=decode(self.source/(key+".hidden"),key,(*ids.shape,768)))


def hashes(student,opt):
    gradients={};weights={};adam={}
    def info(x):
        z=x.detach().contiguous().cpu()
        return dict(shape=list(z.shape),dtype=str(z.dtype),sha256=h(z.numpy().tobytes()))
    for name,p in student.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():raise ValueError("Missing or nonfinite gradient")
        gradients[name]=info(p.grad);weights[name]=info(p)
        state=opt.state[p]
        if set(state)!={"step","exp_avg","exp_avg_sq"}:raise ValueError("Incomplete Adam state")
        adam[name]={k:info(v) for k,v in state.items()}
    def bind(x):return h(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode())
    return dict(gradients=bind(gradients),weights=bind(weights),adam=bind(adam),parameter_tensors=len(weights))


def run(out,canonical):
    for name in ("bench.py","cache.py","identities.json"):
        b=subprocess.check_output(["git","show",PIN+":workstreams/quantum_extensions/language_teacher_cache/"+name],cwd=ROOT)
        assert (SRC/name).read_bytes().replace(b"\r\n",b"\n")==b
    source=SRC/"run-01";reported=read(source/"result.json")
    model_path,windows,meta=bench.rows(canonical)
    assert meta==read(SRC/"identities.json")
    teacher=bench.GPT2LMHeadModel.from_pretrained(model_path,local_files_only=True,use_safetensors=True,
                  torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval()
    binding=cache.Binding(teacher,bench.P["teacher"])
    capture=out/"fresh-capture";capture.mkdir(exist_ok=True)
    write(out/"binding-diagnostic.json",{"original":reported["binding"],"current":binding.identity})
    reqs=[];entries=[]
    for ws,entry in zip(windows,reported["captures"]):
        req=bench.request(binding,ws);key=cache.key(req);_,ids,attn,owned,_=bench.tensors(ws)
        path=source/(entry["key"]+".hidden")
        stored=decode(path,entry["key"],(*ids.shape,768))
        with torch.inference_mode():
            direct=teacher.transformer(input_ids=ids,attention_mask=attn,use_cache=False).last_hidden_state
            assert torch.equal(direct,stored)
            fresh=cache.put(capture,req,direct)
            assert torch.equal(direct,decode(fresh,key,tuple(direct.shape)))
            j=bench.targets(teacher,direct,ws)
            assert j==entry["target_digests"]
            for tile,part in zip(direct[:,:-1][owned].split(16),stored[:,:-1][owned].split(16)):
                assert torch.equal(teacher.lm_head(tile),teacher.lm_head(part))
        entries.append(dict(key=key,original_key=entry["key"],identical_execution_key=key==entry["key"],file_sha256=h(path.read_bytes()),bytes=path.stat().st_size,
                       owned=int(owned.sum()),vocabulary=teacher.config.vocab_size))
        reqs.append((ids,attn,key,ws))
    reader=IndependentReader(capture)
    proxy=torch.nn.Module();proxy.transformer=reader;proxy.lm_head=teacher.lm_head;proxy.eval()
    observations={}
    for arm,seed in (("kd",872101),("full_r2",872113)):
        routes={}
        for mode,t in (("cached",proxy),("online",teacher)):
            bench.lt.seed_run(seed)
            cfg=bench.lt.TrainConfig(corpus="wikitext2",seed=seed,**bench.P["base_config"],**bench.P["arms"][arm])
            cfg2=bench.GPT2Config(vocab_size=50257,n_positions=cfg.positions,n_layer=cfg.student_layers,n_head=cfg.student_heads,
                 n_embd=cfg.student_width,use_cache=False,bos_token_id=50256,eos_token_id=50256,
                 resid_pdrop=cfg.dropout,embd_pdrop=cfg.dropout,attn_pdrop=cfg.dropout)
            cfg2._attn_implementation="sdpa"
            model=bench.GPT2LMHeadModel(cfg2);opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
            scaler=torch.amp.GradScaler("cpu",enabled=False)
            rows=[]
            for step,b in enumerate((0,1,0,1)):
                reader.data=reqs[b]
                start=time.perf_counter()
                result=bench.lt.train_step(t,model,opt,scaler,windows[b],cfg,50256)
                timing=time.perf_counter()-start
                state=hashes(model,opt)
                expected=reported["trajectories"][arm][mode][step]
                assert all(state[k]==expected["state"][k] for k in state) and state["parameter_tensors"]==76
                assert h(cache.encoded(result))==expected["outcome_sha256"]
                assert all(int(opt.state[p]["step"])==step+1 for p in model.parameters())
                rows.append(dict(step=step+1,batch=b,elapsed=timing,state=state,objective_sha256=expected["outcome_sha256"]))
            routes[mode]=rows
            del model,opt
        observations[arm]=routes
    assert all(p.grad is None for p in teacher.parameters())
    _,ids,attn,owned,position=bench.tensors(windows[0]);req=bench.request(binding,windows[0])
    key=cache.key(req);source_file=capture/(key+".hidden");loaded=decode(source_file,key,(*ids.shape,768))
    fresh=out/"guards";fresh.mkdir(exist_ok=True)
    cache.put(fresh,req,loaded);cache.put(fresh,req,loaded)
    def reject(fn,errors=(ValueError,FileNotFoundError)):
        try:fn()
        except errors:return True
        raise AssertionError("Incorrect cache input accepted")
    wrong=copy.deepcopy(req);wrong["owned"]["sha256"]="a"*64
    bad=cache.key(wrong)
    guards={"wrong_owned_key":reject(lambda:cache.get(fresh,wrong)),
      "visible_wrong_request":reject(lambda:reader(input_ids=ids,attention_mask=attn.logical_not(),use_cache=False,return_dict=True)),
      "different_payload_same_key":reject(lambda:cache.put(fresh,req,loaded+1)),
      "fp16_storage_rejected":reject(lambda:cache.put(fresh,req,loaded.half())),
      "wrong_dimensions":reject(lambda:cache.put(fresh,req,loaded[:,:,:4]))}
    path=fresh/(key+".hidden"); buf=bytearray(path.read_bytes());buf[-1]^=1;path.write_bytes(buf)
    guards["corrupt_payload"]=reject(lambda:cache.get(fresh,req))
    teacher.train();guards["mode"]=reject(binding.check);teacher.eval()
    with torch.no_grad():next(teacher.parameters()).flatten()[0].add_(1)
    guards["mutated_parameter"]=reject(binding.check)
    write(out/"parity.json",dict(source=PIN,affinity=psutil.Process().cpu_affinity(),captures=entries,routes=observations,
        guards=guards,teacher_gradients=0,scientific_fits=0,protected_rows=0))
    print("passed two real captures, 16 optimizer updates, 76 gradients/parameters/Adam states per update, all guards",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--canonical",type=Path,required=True)
    a=p.parse_args();run(a.out,a.canonical)
