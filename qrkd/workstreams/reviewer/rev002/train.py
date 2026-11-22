"""Run the prespecified REV-002 train-only trajectories and independently seal raw models."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import psutil
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path.insert(0,str(REPO/"src"))
from qrkd import approximated_training as apx, surrogates
from qrkd.training import model_digest
from qrkd.vision_models import build_vision_model

def h(b):return sha256(b).hexdigest()
def packed(obj):return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def read(p):return json.loads(p.read_bytes())
def save(p,obj):
    tmp=p.with_suffix(p.suffix+".partial")
    with tmp.open("xb") as f:f.write(packed(obj)+b"\n")
    tmp.replace(p)
def git(*args):return subprocess.check_output(["git",*args],cwd=REPO)
def load(p):return torch.load(p,weights_only=True,map_location="cpu")
def weights(model,gradient=False):
    return torch.cat([(p.grad if gradient else p).detach().flatten() for p in model.parameters()]).clone()
def tensor_save(path,obj):
    tmp=path.with_suffix(".partial.pt")
    torch.save(obj,tmp);tmp.replace(path)
    return h(path.read_bytes())
def runtime():
    proc=psutil.Process();proc.cpu_affinity([5]);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return {"pid":proc.pid,"cpu":proc.cpu_affinity(),"threads":torch.get_num_threads(),"torch":str(torch.__version__),
            "commit":git("rev-parse","HEAD").decode().strip(),"dirty_tracked":git("status","--porcelain","-uno").decode().strip(),"device":"cpu"}
CFG=read(HERE/"protocol.json")
EN=read(HERE/"enrollment.json")

class Study:
    def __init__(self,root):
        start=time.perf_counter();self.root=root;art=root/"artifacts";src=root/"data/vision/MNIST/raw"
        image=src/"train-images-idx3-ubyte"
        assert h(image.read_bytes())==EN["data_sha256"]
        self.pixels=np.memmap(image,"uint8","r",offset=16,shape=(60000,28,28))
        self.labels_path=src/"train-labels-idx1-ubyte"
        assert h(self.labels_path.read_bytes())=="65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5"
        # The training stage seeks only scheduled fit bytes after verification of the public source receipt.
        teacher=art/"base002-comparative-teacher-mnist-d1/teacher.pt"
        assert h(teacher.read_bytes())==CFG["teacher"]
        self.teacher=build_vision_model("mnist","teacher").eval().requires_grad_(False)
        self.teacher.load_state_dict(load(teacher)["model"])
        old=art/"SUR-001-D1-20261122";manifest=read(old/"manifest.json")
        assert h((old/"manifest.json").read_bytes())=="aafa223f312e78d25e78efc07eb59ca7a3c78a802695941a5220e2cc6182174c"
        start_fit=time.perf_counter();self.ny={};self.map_sources={}
        for role in ("student","teacher"):
            rel=f"fit/mnist-EXT-YZ3-F-v1-{role}/NY-refresh.pt";f=old/rel;digest=h(f.read_bytes())
            assert digest==manifest["files"][rel]["sha256"];self.map_sources[role]=digest
            self.ny[role]=surrogates.Surrogate("NY",surrogates.STRONG,**load(f)).eval().requires_grad_(False)
        self.provision_load_wall=time.perf_counter()-start_fit
        self.exact=surrogates.Surrogate("STRUCT",surrogates.STRONG).eval().requires_grad_(False)
        self.cold_wall=time.perf_counter()-start
    def x(self,ids,shift):
        x=torch.from_numpy(self.pixels[ids].copy()).float()[:,None]/255
        if shift:
            y=torch.zeros_like(x);y[:,:,:,2:]=.7*x[:,:,:,:-2];return y
        return x
    def y(self,ids,lane):
        assert set(ids)<=set(EN["physical_ids"][lane])
        with self.labels_path.open("rb") as f:
            y=[]
            for i in ids:
                f.seek(8+i);y.append(f.read(1)[0])
        return torch.tensor(y,dtype=torch.long)

def tapes(seed):
    rng=random.Random(f"REV-002-R1/data/{seed}")
    batches=[]
    for epoch in range(2):
        ids=EN["physical_ids"]["fit"].copy();rng.shuffle(ids)
        batches.extend(ids[s:s+16] for s in range(0,512,16))
    rg=random.Random(f"REV-002-R1/pairs/{seed}")
    flat=[rg.sample(range(256),32) for _ in batches]
    assert {"batches":h(packed(batches)),"pairs":h(packed(flat))}==EN["schedules"][str(seed)]
    return batches,[torch.tensor([divmod(x,16) for x in b],dtype=torch.long) for b in flat]

def bind(study,arm):
    return study.ny.copy() if arm in ("YZ3-NY16","YZ3-ONLINE16") else {"teacher":study.exact,"student":study.exact}
def values(tap,pairs,arm,role,maps):
    if arm.startswith("R2"):
        name={"R2-exact":"dense","R2-cap1":"cap1","R2-cap2":"cap2"}[arm]
        return apx.side_values(tap.double().flatten(1),pairs,"f2",name,teacher=role=="teacher")
    return maps[role].from_rows(surrogates.coordinates(tap.double(),surrogates.STRONG),pairs)
def objective(work,student,images,y,pairs,arm,maps):
    logits,tap=student.forward_features(images)
    with torch.no_grad():teacher,t=work.teacher.forward_features(images)
    ce=F.cross_entropy(logits,y)
    kd=4*F.kl_div((logits/2).log_softmax(1),(teacher/2).softmax(1),reduction="batchmean")
    aux=ce.new_zeros(())
    if arm!="KD":
        with torch.no_grad():tk=values(t,pairs,arm,"teacher",maps)
        sk=values(tap,pairs,arm,"student",maps)
        aux=F.huber_loss(sk,tk,delta=1.)
    return .5*(ce+kd)+.025*aux,ce,kd,aux

def refresh(work,model,batches,step,folder):
    wall=time.perf_counter(); ids=batches[step-2][:8]+batches[step-1][:8]
    assert len(set(ids))==16 and set(ids)<=set(EN["physical_ids"]["fit"])
    history=[step-1,step];views=[i>=33 for i in history]
    x=torch.cat([work.x(ids[:8],views[0]),work.x(ids[8:],views[1])])
    models={};ranks={}
    with torch.no_grad():
        for role,m in (("student",model),("teacher",work.teacher)):
            raw=m.forward_features(x)[1]
            f,spec=surrogates.make_nystrom(surrogates.STRONG,surrogates.coordinates(raw.double(),surrogates.STRONG))
            models[role]=f.eval().requires_grad_(False);ranks[role]=int((spec>1e-8).sum())
    path=folder/f"map{step}.pt";digest=tensor_save(path,{k:v.state_dict() for k,v in models.items()})
    return models,{"step":step,"ids":ids,"views":views,"history":history,"ranks":ranks,"sha256":digest,"wall":time.perf_counter()-wall,"n_oracle_gram":512}

def run_cell(work,seed,arm,run,root):
    dest=root/f"{seed}-{arm}"
    if dest.exists():
        done=read(dest/"result.json")
        assert done["source"]==run["commit"] and done["seed"]==seed and done["arm"]==arm
        assert all(h((dest/f).read_bytes())==v for f,v in done["files"].items())
        return
    folder=root/(f"{seed}-{arm}."+str(os.getpid())+".pending")
    folder.mkdir()
    begin=time.perf_counter();process=time.process_time()
    torch.manual_seed(seed)
    model=build_vision_model("mnist","student").train();opt=torch.optim.Adam(model.parameters(),lr=.001)
    maps=bind(work,arm);batches,pairs=tapes(seed)
    init=model_digest(model);files={};steps=[];refits=[];states={};diagnostic_wall=0.;store_wall=0.;first=0.
    def checkpoint(step):
        nonlocal store_wall
        clock=time.perf_counter();name=f"step{step}.pt";files[name]=tensor_save(folder/name,model.state_dict());states[str(step)]=model_digest(model);store_wall+=time.perf_counter()-clock
    checkpoint(0)
    status="complete";failed=None
    for t,(ids,idx) in enumerate(zip(batches,pairs),1):
        x=work.x(ids,t>=33);y=work.y(ids,"fit")
        old=weights(model) if t==1 else None
        tic=time.perf_counter();cpu=time.process_time()
        try:
            opt.zero_grad(set_to_none=True)
            value,ce,kd,aux=objective(work,model,x,y,idx,arm,maps)
            assert torch.isfinite(value);value.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            g=weights(model,True) if t==1 else None;opt.step()
        except apx.CutoffBoundary as e:
            status="unavailable_cutoff";failed={"step":t,"row":e.row,"cut":e.cut,"relative_gap":e.gap,"model":model_digest(model)}
            break
        elapsed=time.perf_counter()-tic
        steps.append({"step":t,"ce":ce.item(),"kd":kd.item(),"relation":aux.item(),"objective":value.item(),"optimizer_wall":elapsed,"optimizer_cpu":time.process_time()-cpu})
        if t==1:
            first=elapsed;clock=time.perf_counter();files["step1_grad_update.pt"]=tensor_save(folder/"step1_grad_update.pt",{"g":g,"delta":weights(model)-old});diagnostic_wall+=time.perf_counter()-clock
        if t in CFG["checkpoints"]:checkpoint(t)
        if t in CFG["landmark_refresh_after_updates"] and arm=="YZ3-ONLINE16":
            maps,rec=refresh(work,model,batches,t,folder);refits.append(rec);files[f"map{t}.pt"]=rec["sha256"]
    assert all(p.grad is None for p in work.teacher.parameters())
    elapsed=time.perf_counter()-begin
    result={"source":run["commit"],"seed":seed,"arm":arm,"status":status,"failure":failed,"init":init,"states":states,"files":files,"updates":steps,"refits":refits,
      "first_optimizer_wall":first,"full_cell_wall":elapsed,"full_cell_cpu":time.process_time()-process,"diagnostic_wall":diagnostic_wall,"checkpoint_serialization_wall":store_wall,"process_peak_rss":getattr(psutil.Process().memory_info(),"peak_wset",None),"teacher":model_digest(work.teacher),"tape":EN["schedules"][str(seed)],"training_examples":len(steps)*16}
    save(folder/"result.json",result);folder.rename(dest)
    print(json.dumps({"seed":seed,"arm":arm,"updates":len(steps),"status":status,"wall":elapsed}),flush=True)

def main():
    pa=argparse.ArgumentParser();pa.add_argument("canonical",type=Path);pa.add_argument("raw",type=Path);pa.add_argument("--seeds",type=int,choices=[2,6],required=True)
    args=pa.parse_args();run=runtime();assert not run["dirty_tracked"]
    args.raw.mkdir(parents=True,exist_ok=True)
    work=Study(args.canonical)
    if not (args.raw/"setup.json").exists():
        save(args.raw/"setup.json",{"run":run,"enrollment_file":h((HERE/"enrollment.json").read_bytes()),"protocol":h((HERE/"protocol.json").read_bytes()),"upstream":work.map_sources,"full_setup_wall":work.cold_wall,"map_provision_wall":work.provision_load_wall})
    else:
        origin=read(args.raw/"setup.json")["run"]["commit"]
        deps=["workstreams/reviewer/rev002/train.py","workstreams/reviewer/rev002/protocol.json","workstreams/reviewer/rev002/enrollment.json","src/qrkd"]
        assert not git("diff",origin,run["commit"],"--",*deps), "Numerical source changed since the first tranche."
        run["execution_commit"]=run["commit"]
        run["commit"]=origin
    for seed in CFG["seeds"][:args.seeds]:
        order=CFG["arms"].copy();random.Random(f"REV-002-R1/arm-order/{seed}").shuffle(order)
        for arm in order:run_cell(work,seed,arm,run,args.raw)
if __name__=="__main__":main()
