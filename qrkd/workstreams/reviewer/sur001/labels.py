"""Validate every retained exact kernel value and two-endpoint angle gradient used to fit a surrogate."""
from verify import circuit, read, vectors
import hashlib
import json
import random
from pathlib import Path
import sys
import numpy as np
import torch


def main(store):
    torch.set_num_threads(1)
    p=store/"SUR-001-D1-20261122"/"fit"
    banks={"mnist":store/"BANK-001-B1-MNIST-20261122","wiki":store/"BANK-001-B1-WIKITEXT-20261122-R2"}
    count=0
    largest=0.
    for name,bank in banks.items():
        rows=read(bank/"fit.rows.json")
        keys=[r["key"] for r in rows]
        ranked=sorted({r["group_id"] for r in rows},key=lambda g:hashlib.sha256(("sur001-d1/"+g).encode()).digest())
        for target in ("S01-F1","EXT-YZ3-F-v1"):
            for role in ("teacher","student"):
                raw=vectors(bank,"fit",0,role,keys)
                if target=="S01-F1":
                    x=raw.flatten(1) if name=="mnist" else raw.reshape(len(raw),32,-1).mean(2)
                    x=x.reshape(len(x),-1,4).sum(1)
                else:
                    if name=="mnist":
                        h,w=raw.shape[-2:]
                        tiles=[raw[:,:,i*h//2:(i+1)*h//2,j*w//2:(j+1)*w//2].flatten(1) for i in range(2) for j in range(2)]
                        u=torch.stack([t.mean(1) for t in tiles]+[(t.square().mean(1)+1e-8).sqrt() for t in tiles],dim=1)
                    else:
                        d=raw.shape[-1]
                        u=torch.stack([raw[:,i*d//8:(i+1)*d//8].mean(1) for i in range(8)],dim=1)
                    x=(torch.pi/2)*torch.tanh(u/(1+u.square().mean(1,keepdim=True)).sqrt())
                directory=p/(name+"-"+target+"-"+role)
                receipt=read(directory/"receipt.json")
                for j,(stage,seed) in enumerate((("base",17071),("refresh",17072))):
                    group=set(ranked[j::2])
                    allowed=[i for i,r in enumerate(rows) if r["group_id"] in group]
                    choices=[(lo,hi) for idx,lo in enumerate(allowed) for hi in allowed[idx+1:]]
                    expected=random.Random(seed).sample(choices,128)
                    names=[keys[i] for i in random.Random(seed+900).sample(allowed,8)]
                    assert names==receipt["stages"][stage]["new_landmarks"]
                    with np.load(directory/("targets-"+stage+".npz")) as raw_labels:
                        pairs=torch.as_tensor(raw_labels["pairs"],dtype=torch.long)
                        assert pairs.tolist()==[list(pp) for pp in expected]
                        a,b=[x[pairs[:,k]].detach().requires_grad_() for k in (0,1)]
                        if target=="S01-F1":
                            values=torch.cos((a-b)/2).square().prod(1)
                        else:
                            values=(circuit(a).conj()*circuit(b)).sum(1).abs().square()
                        ga,gb=torch.autograd.grad(values.sum(),(a,b))
                        for tensor,label in ((values,"values"),(ga,"grad_left"),(gb,"grad_right")):
                            err=float(np.abs(tensor.detach().numpy()-raw_labels[label]).max())
                            largest=max(largest,err)
                            assert err<1e-12,(name,target,role,stage,label,err)
                        count+=len(pairs)
    return {"pair_label_vectors":count,"independent_values":count,"two_endpoint_angle_derivative_vectors":2*count,
            "max_abs_value_or_angle_partial":largest,"verified_landmark_schedules":16}


if __name__=="__main__":
    print(json.dumps(main(Path(sys.argv[1])),indent=2))
