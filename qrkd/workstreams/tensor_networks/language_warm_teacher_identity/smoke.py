"""Run 16 independent full-parameter Huber derivatives on a small artificial feature model."""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

from capture import gram,pulled_vectors
from permutations_r1 import evaluate,measure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native_root",type=Path);p.add_argument("output",type=Path);p.add_argument("--cpu",type=int,default=6)
    args=p.parse_args()
    import psutil
    psutil.Process().cpu_affinity([args.cpu])
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(33019)
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"language_warm_r1"))
    import probe
    _,native=probe.native_sources(args.native_root.resolve())
    from qrkd.language_training import Window
    class Fake(torch.nn.Module):
        def __init__(self,width):
            super().__init__()
            self.words=torch.nn.Embedding(41,width)
            self.lm_head=torch.nn.Linear(width,41,bias=False)
    student=Fake(64).train()
    teacher=Fake(96).eval().requires_grad_(False)
    params=tuple(student.parameters())
    api=SimpleNamespace(_hidden=lambda m,ids,att:m.words(ids),_eligible_positions=native._eligible_positions,
                        _banks=native._banks,relations=native.relations,collate=native.collate,tiled_token_sums=native.tiled_token_sums)
    windows=[];raw={"anchors":[]};bs=[]
    for i in range(4):
        batch=[]
        for j,size in enumerate((128,14+i,17+i,9+i)):
            ids=torch.randint(0,41,(size,)).tolist()
            if j==0:
                for k,x in zip((63,84,105,126),(4*i,4*i+1,4*i+2,4*i+3)):ids[k]=x
            batch.append(Window(f"toy-{i}-{j}",0,0,64 if j==0 else 1,tuple(ids)))
        windows.append(batch)
        vecs,r=pulled_vectors(torch,api,teacher,student,batch,{"head_tile_tokens":16},{"huber_delta":1},0,lambda:None)
        r["gram"]=gram(torch,vecs);raw["anchors"].append(r)
        bs.append(torch.cat([z.reshape(-1) for z in vecs[0]]).double())
    out=evaluate(raw)
    def pairs(model,w):
        z=model.words(torch.tensor(w.ids))[[63,84,105,126]]
        # Independent REFERENCE: four explicit occurrence scalars, duplicate 01 retained.
        c=z.reshape(4,32,-1).mean(-1)
        a=torch.stack([c[:,k::4].sum(1) for k in range(4)],dim=1)/math.sqrt(32)
        return torch.stack([torch.cos(.5*(a[u]-a[v])).square().prod() for u,v in ((0,1),(1,2),(0,1),(2,3))])
    cells={};norm_error=0.;cos_error=0.;weight_sensitivity=[]
    for i in range(4):
        for j in range(4):
            ss=pairs(student,windows[i][0]);tt=pairs(teacher,windows[j][0]).detach()
            h=4*torch.nn.functional.huber_loss(ss,tt,delta=1)
            gs=torch.autograd.grad(h,params,allow_unused=True)
            g=torch.cat([(v if v is not None else torch.zeros_like(q)).detach().reshape(-1) for v,q in zip(gs,params)]).double()
            n=g.norm().item();c=(bs[i]@g/(bs[i].norm()*n)).item()
            ref=measure(raw["anchors"][i],raw["anchors"][j]["teacher"])
            norm_error=max(norm_error,abs(n-ref["relation_l2"])/n)
            cos_error=max(cos_error,abs(c-ref["cosine"]))
            cells[i,j]=c
            if i==j:
                # Deliberately drop the repeated edge, retaining the old per-occurrence coefficient.
                sw=pairs(student,windows[i][0])
                hw=.5*(sw[[0,1,3]]-tt[[0,1,3]]).square().sum()
                bad=torch.autograd.grad(hw,params,allow_unused=True)
                bad=torch.cat([(v if v is not None else torch.zeros_like(q)).reshape(-1) for v,q in zip(bad,params)]).double()
                weight_sensitivity.append((g-bad).norm().item())
    assert norm_error<1e-4 and cos_error<3e-6 and max(weight_sensitivity)>1e-5
    mean_error=max(abs(sum(cells[i,j] for i,j in enumerate(row["assign"]))/4-row["mean_cosine"]) for row in out["permutations"])
    assert mean_error<3e-6
    # The base direction is nonzero yet every edge Jacobian is zero.
    null={"anchors":[{"gram":[[1,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]],
                      "student":[.5,.2,.9],"teacher":[.1,.4,.7]} for _ in range(4)]}
    nz=evaluate(null)
    assert nz["undefined_scores"]==24 and "identity_rank_interval" not in nz
    tied={"anchors":[{"gram":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                      "student":[.5,.2,.9],"teacher":[.1,.4,.7]} for _ in range(4)]}
    tt=evaluate(tied);assert tt["identity_rank_interval"]==[1,24]
    result={"direct_cells":16,"bijections":24,"full_derangements":9,"max_relative_relation_l2_error":norm_error,
            "max_signed_cosine_abs_error":cos_error,"max_assignment_mean_abs_error":mean_error,
            "wrong_duplicate_weight_detection_max_l2":max(weight_sensitivity),"null_entirely_undefined":24,
            "all_equal_rank_interval":tt["identity_rank_interval"],"cuda_initialized":torch.cuda.is_initialized(),
            "real_model_loads":0,"updates":0,"development_scores":0}
    assert not args.output.exists()
    probe.write(args.output,result);print(json.dumps(result))


if __name__=="__main__":
    main()
