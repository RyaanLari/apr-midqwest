"""Rescore sealed CNNs directly and check exposed feature derivatives with independent gate algebra."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sur001"))
from verify import state

def forward(x,weights):
    h=x
    for j in (1,2):h=F.relu(F.conv2d(h,weights[f"trunk.conv{j}.weight"],padding=1))
    h=F.adaptive_avg_pool2d(F.max_pool2d(h,2),4)
    tap=F.relu(F.conv2d(h,weights["trunk.conv3.weight"]))
    hidden=F.relu(F.linear(tap.flatten(1),weights["fc.weight"],weights["fc.bias"]))
    return F.linear(hidden,weights["head.weight"],weights["head.bias"]),tap
def load(p):return torch.load(p,weights_only=True,map_location="cpu")
def gates(x,y,landmarks):
    left,right=state(x),state(y)
    if landmarks is None:return (left.conj()*right).sum(1).abs().square()
    factor=landmarks["transform"];basis=landmarks["landmark_states"]
    l=((left@basis.conj().T).abs().square()@factor)
    r=((right@basis.conj().T).abs().square()@factor)
    return (l*r).sum(1)
def signals(tap,pairs,lm):
    endpoints=[tap[pairs[:,i]].double().detach().requires_grad_() for i in (0,1)]
    out=gates(*endpoints,lm);g=torch.autograd.grad(out.sum(),endpoints)
    return out.detach(),torch.cat([v.flatten(1) for v in g],1).detach()
def paired(a,b):
    d=(a-b).flatten();r=b.flatten();x=a.flatten()
    return float(d.norm()/r.norm()),float(x@r/(x.norm()*r.norm()))
def main(can,raw):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    obj=json.loads(subprocess.check_output(["git","show","29154ed:workstreams/tensor_networks/sur002/cohorts.json"]))
    domain=can/"data/vision/MNIST/raw"
    image=(domain/"train-images-idx3-ubyte").read_bytes()
    assert hashlib.sha256(image).hexdigest()=="ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db"
    pix=np.frombuffer(image,np.uint8,offset=16).reshape(60000,28,28)
    labels=(domain/"train-labels-idx1-ubyte").read_bytes()[8:]
    slots=list(range(0,1536,17)); rows=[obj["quality"][i] for i in slots];probes=obj["probes"]
    pairs=torch.tensor(obj["probe_pairs"],dtype=torch.long); pp=len(pairs)
    prior=can/"artifacts/SUR-001-D1-20261122/fit"; teacher=load(can/"artifacts/base002-comparative-teacher-mnist-d1/teacher.pt")["model"]
    quality={(r["condition"],r["seed"],r["arm"],r["view"]):r for r in json.loads((raw/"quality.json").read_bytes())["rows"]}
    terminal={(r["condition"],r["seed"],r["arm"],r["view"]):r for r in json.loads((raw/"terminal_diagnostics.json").read_bytes())["measurements"]}
    checks=[]; values=0;partial=0;max_fd=0.
    for cond,seed in [("native_clean",250301),("native_switch",250313),("wide_switch",250337)]:
        for arm in ("STRUCT","NY16","ONLINE16"):
            stem=f"{cond}.{seed}.{arm}"
            weights=load(raw/"states"/(stem+".final.pt"));ny={}
            if arm=="NY16":ny={r:load(prior/f"mnist-EXT-YZ3-F-v1-{r}"/"NY-refresh.pt") for r in ("teacher","student")}
            if arm=="ONLINE16":ny=load(raw/"states"/(stem+".refresh96.pt"))
            for view in ("clean","shifted"):
                def img(rows):
                    a=torch.from_numpy(pix[rows].copy())[:,None].float()/255
                    if view=="shifted":
                        shifted=torch.zeros_like(a);shifted[:,:,:,2:]=a[:,:,:,:-2]*.7;a=shifted
                    return a
                y,taps=forward(img(rows),weights);g=torch.tensor([labels[i] for i in rows],dtype=torch.long);record=quality[cond,seed,arm,view]
                losses=F.cross_entropy(y,g,reduction="none").double();er=max(abs(a-b) for a,b in zip(losses.tolist(),[record["ce_by_image"][i] for i in slots]))
                assert er<5e-6 and y.argmax(1).tolist()==[record["predictions"][i] for i in slots]
                ref=terminal[cond,seed,arm,view]["diagnostic"]
                taps={r:forward(img(probes),s)[1] for r,s in (("teacher",teacher),("student",weights))}
                signs=torch.where(torch.arange(pp)%2==0,1.,-1.)[:,None]
                results={}
                for role,tap in taps.items():
                    exact,j=signals(tap,pairs,None);approx,j2=signals(tap,pairs,ny.get(role));results[role]=(exact,approx,j,j2)
                    rmse=float((exact-approx).square().mean().sqrt());rel,cos=paired(j2,j)
                    actual=ref[role]
                    assert max(abs(actual["value_rmse"]-rmse),abs(actual["gradient"]["relative"]-rel),abs(actual["gradient"]["cosine"]-cos))<2e-8
                    if view=="shifted" and role=="student":
                        direction=torch.linspace(-.6,.4,tap.numel(),dtype=torch.float64).reshape_as(tap); direction/=direction.norm()
                        dx=direction[pairs[:,0]];dy=direction[pairs[:,1]]
                        ad=float((signs[:,0]*(j2*torch.cat((dx.flatten(1),dy.flatten(1)),1)).sum(1)).sum())
                        e=1e-5
                        xp=tap.double()+e*direction;xm=tap.double()-e*direction
                        fd=float(((gates(xp[pairs[:,0]],xp[pairs[:,1]],ny.get(role))-gates(xm[pairs[:,0]],xm[pairs[:,1]],ny.get(role)))*signs[:,0]).sum()/(2*e))
                        max_fd=max(max_fd,abs(fd-ad));assert abs(fd-ad)<1e-7
                    values+=2*pp;partial+=2*j.numel()
                sk,sa,sj,sja=results["student"];tk,ta,_,_=results["teacher"]
                def scatter(j,delta):
                    split=(j*delta.clamp(-1,1)[:,None]/pp).reshape(pp,2,-1)
                    total=torch.zeros(len(probes),split.shape[-1],dtype=split.dtype)
                    for i,pair in enumerate(pairs.tolist()):
                        total[pair[0]]+=split[i,0];total[pair[1]]+=split[i,1]
                    return total
                rel,cos=paired(scatter(sja,sa-ta),scatter(sj,sk-tk))
                assert max(abs(rel-ref["shared_row_huber_gradient"]["relative"]),abs(cos-ref["shared_row_huber_gradient"]["cosine"]))<2e-8
                checks.append({"condition":cond,"seed":seed,"arm":arm,"view":view,"correct":int((g==y.argmax(1)).sum()),"max_ce_delta":er,"joint_huber_relative":rel,"joint_huber_cosine":cos})
    return {"heldout_replayed_model_views":len(checks),"physical_quality_rows_each":len(slots),"genuine_forward_scores":len(slots)*len(checks),"value_checks":values,"raw_endpoint_partials_recomputed":partial,"max_signed_directional_fd_error":max_fd,"checks":checks}
if __name__=="__main__":print(json.dumps(main(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
