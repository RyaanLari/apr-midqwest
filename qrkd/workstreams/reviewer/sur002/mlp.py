"""Check the MLP core result directly from its real student and fitted weights."""
from pathlib import Path
import json,math,sys
import numpy as np
import torch
import torch.nn.functional as F
from native import forward, load, paired, signals
import subprocess

def approximation(x, w):
    tiles=x.reshape(len(x),12,2,2,2,2).permute(0,2,4,1,3,5).reshape(len(x),4,-1)
    u=torch.cat((tiles.mean(2),(tiles.square().mean(2)+1e-8).sqrt()),1)
    a=.5*math.pi*torch.tanh(u/(1+u.square().mean(1,keepdim=True)).sqrt())
    phi=torch.cat((a.sin(),a.cos()),1)
    proj=F.linear(torch.tanh(F.linear(phi,w["network.0.weight"],w["network.0.bias"])),w["network.2.weight"],w["network.2.bias"])
    return proj/proj.norm(dim=1,keepdim=True).clamp_min(1e-14)

def main(can,raw):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    co=json.loads(subprocess.check_output(["git","show","29154ed:workstreams/tensor_networks/sur002/cohorts.json"]))
    data=np.frombuffer((can/"data/vision/MNIST/raw/train-images-idx3-ubyte").read_bytes(),np.uint8,offset=16).reshape(-1,28,28)
    target=(can/"data/vision/MNIST/raw/train-labels-idx1-ubyte").read_bytes()[8:]
    ids=co["quality"][::19]
    gold=torch.tensor([target[i] for i in ids],dtype=torch.long)
    p=torch.tensor(co["probe_pairs"],dtype=torch.long)
    prior=can/"artifacts/SUR-001-D1-20261122/fit/mnist-EXT-YZ3-F-v1-student/MLP-VG-base.pt"
    mlp=load(prior); result={}
    quality=json.loads((raw/"quality.json").read_bytes())["rows"]
    records=json.loads((raw/"terminal_diagnostics.json").read_bytes())["measurements"]
    for cond,seed in [("native_clean",250301),("wide_switch",250337)]:
        view="clean" if cond=="native_clean" else "shifted"
        key=(cond,seed,"MLPVG",view)
        def row(records):return next(r for r in records if tuple(r[k] for k in ("condition","seed","arm","view"))==key)
        def tensor(ids):
            x=torch.from_numpy(data[ids].copy()).float()[:,None]/255
            if view=="shifted":
                y=torch.zeros_like(x);y[:,:,:,2:]=.7*x[:,:,:,:-2];return y
            return x
        w=load(raw/"states"/f"{cond}.{seed}.MLPVG.final.pt")
        logits,_=forward(tensor(ids),w)
        actual=row(quality)
        ce=F.cross_entropy(logits,gold,reduction="none");err=max(abs(a-b) for a,b in zip(ce.tolist(),actual["ce_by_image"][::19]))
        assert logits.argmax(1).tolist()==actual["predictions"][::19] and err<2e-6
        raw_features=forward(tensor(co["probes"]),w)[1].double()
        exact,j=signals(raw_features,p,None)
        x,y=[raw_features[p[:,i]].detach().requires_grad_() for i in (0,1)]
        v=(approximation(x,mlp)*approximation(y,mlp)).sum(1).square()
        jl,jr=torch.autograd.grad(v.sum(),(x,y));jac=torch.cat((jl.flatten(1),jr.flatten(1)),1)
        norm,cos=paired(jac,j);rmse=float((v.detach()-exact).square().mean().sqrt())
        rec=row(records)["diagnostic"]["student"]
        assert max(abs(norm-rec["gradient"]["relative"]),abs(cos-rec["gradient"]["cosine"]),abs(rmse-rec["value_rmse"]))<1e-8
        result[cond]={"seed":seed,"quality_images":len(ids),"max_ce_error":err,"student_relative":norm,"student_cosine":cos,"kernel_rmse":rmse}
    return result
if __name__=="__main__":print(json.dumps(main(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
