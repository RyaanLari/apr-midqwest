"""Independent second-review training loop and source-protected checkpoint replay for the frozen subset."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import zipfile
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import psutil
psutil.Process().cpu_affinity([0])
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parents[3];PIN="e8962a6e03e150afa8939e722d315b559e92034e"
SEED=47000041
ARMS=["KD","R2-cap1","R2-cap2","YZ3-NY16","YZ3-ONLINE16"]
def save(p,x):p.write_bytes((json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode())
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def snapshot(out):
    path=out/"source"
    if not path.exists():
        payload=subprocess.check_output(["git","archive","--format=zip",PIN,"src/qrkd","workstreams/reviewer/rev002"],cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            for e in z.infolist():
                if e.is_dir():continue
                p=path/e.filename;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(e))
    sys.path.insert(0,str(path/"workstreams/reviewer/rev002"));import train
    return train

def tape(en,seed):
    data=random.Random(f"REV-002-R1/data/{seed}");pairgen=random.Random(f"REV-002-R1/pairs/{seed}")
    batches=[];pairs=[]
    for _ in range(2):
        rows=en["physical_ids"]["fit"].copy();data.shuffle(rows)
        for pos in range(0,len(rows),16):
            batches.append(rows[pos:pos+16]);flat=pairgen.sample(range(256),32);pairs.append(flat)
    compact=lambda v:hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    assert {"batches":compact(batches),"pairs":compact(pairs)}==en["schedules"][str(seed)]
    return batches,[torch.tensor([divmod(k,16) for k in row]) for row in pairs]

def values(native,arm,role,x,p,maps):
    if arm.startswith("R2"):
        return native.apx.side_values(x.double().flatten(1),p,"f2",{"R2-exact":"dense","R2-cap1":"cap1","R2-cap2":"cap2"}[arm],teacher=role=="teacher")
    return maps[role].from_rows(native.surrogates.coordinates(x.double(),native.surrogates.STRONG),p)

def run(n,w,arm,out):
    torch.manual_seed(SEED);model=n.build_vision_model("mnist","student").train()
    opt=torch.optim.Adam(model.parameters(),lr=.001);epochs,pairs=tape(n.EN,SEED)
    maps=w.ny.copy() if "16" in arm else {"teacher":w.exact,"student":w.exact}
    digest=n.model_digest
    checkpoints={"0":digest(model)};log=[];refresh=[];state0=checkpoints["0"]
    for step,(ids,p) in enumerate(zip(epochs,pairs),1):
        m0=torch.cat([k.detach().flatten() for k in model.parameters()]) if step==1 else None
        opt.zero_grad(set_to_none=True)
        x=w.x(ids,step>32);y=w.y(ids,"fit")
        z,raw=model.forward_features(x)
        with torch.no_grad():zt,tr=w.teacher.forward_features(x)
        ce=F.cross_entropy(z,y);kd=4*F.kl_div((z/2).log_softmax(1),(zt/2).softmax(1),reduction="batchmean")
        aux=ce.new_zeros(())
        if arm!="KD":
            sk=values(n,arm,"student",raw,p,maps)
            with torch.no_grad():tk=values(n,arm,"teacher",tr,p,maps)
            aux=F.huber_loss(sk,tk,delta=1.)
        total=.5*(ce+kd)+.025*aux;total.backward()
        if step==1:first=torch.cat([a.grad.detach().flatten() for a in model.parameters()]).clone()
        opt.step();assert all(int(opt.state[a]["step"])==step for a in model.parameters())
        if step==1:torch.save({"g":first,"delta":torch.cat([a.detach().flatten() for a in model.parameters()])-m0},out/(arm+"-first.pt"))
        log.append([ce.item(),kd.item(),aux.item(),total.item()])
        if step in (16,32,48,64):
            checkpoints[str(step)]=digest(model)
            if step in (32,64):torch.save(model.state_dict(),out/(arm+f"-{step}.pt"))
        if arm=="YZ3-ONLINE16" and step in (16,32,48):
            earlier=epochs[step-2][:8];later=epochs[step-1][:8]
            assert len(set(earlier+later))==16
            shift=(step-1>32,step>32);sample=torch.cat([w.x(earlier,shift[0]),w.x(later,shift[1])])
            ranks={};moments={}
            with torch.no_grad():
                for role,network in (("student",model),("teacher",w.teacher)):
                    f=network.forward_features(sample)[1].double()
                    mapping,sv=n.surrogates.make_nystrom(n.surrogates.STRONG,n.surrogates.coordinates(f,n.surrogates.STRONG))
                    maps[role]=mapping.eval().requires_grad_(False)
                    ranks[role]=int((sv>1e-8).sum())
                    moments[role]={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in mapping.state_dict().items()}
            refresh.append(dict(step=step,ids=earlier+later,views=shift,ranks=ranks,tensors=moments))
    assert all(v.grad is None for v in w.teacher.parameters())
    result={"arm":arm,"seed":SEED,"init":state0,"states":checkpoints,"updates":log,
            "refresh":refresh,"teacher":digest(w.teacher),"actual_optimizer_steps":64}
    save(out/(arm+".json"),result);print(arm,checkpoints["64"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--canonical",type=Path,required=True)
    a=p.parse_args();torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    n=snapshot(a.out);w=n.Study(a.canonical)
    for arm in ARMS:run(n,w,arm,a.out)
