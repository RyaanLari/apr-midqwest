"""Execute the source-pinned token reduction on a score-free, unequal-length CPU fixture."""
import ast
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

SOURCE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
ROOT=Path(__file__).resolve().parent


def source(file):
    return subprocess.check_output(["git","show",f"{SOURCE}:src/qrkd/{file}.py"])


def methods(file,names,env):
    tree=ast.parse(source(file))
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(selected)==len(names)
    exec(compile(ast.Module(body=selected,type_ignores=[]),file,"exec"),env)
    return SimpleNamespace(**{k:env[k] for k in names})


def logprob(z,temperature):
    x=[float(v)/temperature for v in z]
    mx=max(x)
    den=mx+math.log(math.fsum(math.exp(v-mx) for v in x))
    return np.array([v-den for v in x])


def check(dtype,block):
    # Row lengths 6,3,4,5. Overlapping context for row 3 means only its final token is owned.
    rr=np.random.default_rng(32977)
    shape=(4,6,7)
    s0=rr.normal(size=shape);t0=rr.normal(size=shape)
    labels=torch.tensor(rr.integers(0,7,(4,6)),dtype=torch.int64)
    mask=torch.tensor([[1,1,1,1,1],[1,1,0,0,0],[0,0,1,0,0],[0,1,1,1,0]],dtype=torch.bool)
    s=torch.tensor(s0,dtype=dtype,requires_grad=True);t=torch.tensor(t0,dtype=dtype,requires_grad=True)
    s0=s.detach().numpy().astype(float);t0=t.detach().numpy().astype(float)
    m=SimpleNamespace(lm_head=torch.nn.Identity())
    num=mask.sum().item()
    c=[];k=[];rev=[];grad=np.zeros(shape)
    for row,pos in zip(*np.where(mask.numpy())):
        lp=logprob(s0[row,pos],1)
        owner=labels[row,pos+1].item()
        c.append(-lp[owner])
        ls,lt=logprob(s0[row,pos],2),logprob(t0[row,pos],2)
        q,p=np.exp(lt),np.exp(ls)
        k.append(4*math.fsum(q*(lt-ls)))
        rev.append(4*math.fsum(p*(ls-lt)))
        hard=np.exp(lp);hard[owner]-=1.
        grad[row,pos]=(.5*hard+(p-q))/num
    rows=[]
    for i in range(4):
        cc,kk=block(m,m,s[i:i+1],t[i:i+1],labels[i:i+1],mask[i:i+1],tile=2,temperature=2.,kd=True)
        rows.append((cc,kk))
    objective=sum(.5*(a+b)/num for a,b in rows);objective.backward()
    native_c=math.fsum(v.detach().item() for v,_ in rows);native_k=math.fsum(v.detach().item() for _,v in rows)
    expected_c=math.fsum(c);expected_k=math.fsum(k)
    tol=1e-11 if dtype==torch.float64 else 5e-6
    err=max(abs(native_c-expected_c),abs(native_k-expected_k))
    assert err<tol and t.grad is None
    graderr=float(np.abs(s.grad.detach().numpy()-grad).max())
    assert graderr<tol and np.any(grad)
    c4,k4=block(m,m,s,t,labels,mask,tile=3,temperature=2.,kd=True)
    p=torch.cat((mask,torch.zeros((4,1),dtype=torch.bool)),1)
    sm=s.detach().clone();tm=t.detach().clone();sm[~p]+=torch.arange(7)*47;tm[~p]-=torch.arange(7)*31
    labels2=labels.clone();labels2[:,0]=6-labels2[:,0];labels2[:,1:][~mask]=(6-labels2[:,1:][~mask])
    cp,kp=block(m,m,sm,tm,labels2,mask,tile=3,temperature=2.,kd=True)
    assert cp.item()==c4.item() and kp.item()==k4.item()
    assert max(abs(c4.item()-native_c),abs(k4.item()-native_k))<tol
    naive=math.fsum(rows[i][0].detach().item()/int(mask[i].sum()) for i in range(4))/4
    assert abs(naive-native_c/num)>1e-3 and abs(math.fsum(rev)-expected_k)>1e-3
    return {"owners_per_row":[int(v) for v in mask.sum(1)],"total":num,"native_ce_sum":native_c,"native_already_scaled_kd_sum":native_k,
            "independent_ce_sum":expected_c,"independent_t2_teacher_to_student_kl_sum":expected_k,"preupdate_component_gradient_maximum_abs_difference":graderr,
            "maximum_component_discrepancy":err,"unaligned_reverse_kl_negative_control_delta":math.fsum(rev)-expected_k,
            "unweighted_mean_of_row_ce_negative_control_delta":naive-native_c/num,"largest_microbatch_or_tile_delta":max(abs(c4.item()-native_c),abs(k4.item()-native_k)),
            "masked_student_teacher_and_target_perturbation_equal":True,"teacher_gradient_absent":True}


if __name__=="__main__":
    torch.set_num_threads(1)
    native_b=methods("baselines",["_positive","_prediction_rows","task_cross_entropy","output_kd"],
                     {"torch":torch,"Tensor":torch.Tensor,"F":torch.nn.functional,"math":math})
    native_l=methods("language_training",["_autocast","tiled_token_sums"],{"torch":torch,"nullcontext":nullcontext,"baselines":native_b,"checkpoint":checkpoint})
    tape=json.loads(subprocess.check_output(["git","show","b3cc5896:workstreams/tensor_networks/language_small_effect_roster/tape.json"]))["rows"]
    allkeys=[];counts=[]
    for i,r in enumerate(tape):
        keys=[(win["epoch"],win["document_id"],target) for win in r["windows"] for target in range(win["first_owned"],win["end"])]
        assert r["step"]==i+1 and len(keys)==r["owned_targets"]
        counts.append(len(keys));allkeys.extend(keys)
    assert len(set(allkeys))==len(allkeys)==32976
    bins=[sum(counts[a:b]) for a,b in [(0,42),(42,85),(85,127)]]
    assert bins==[10955,11124,10897]
    out={"native_commit":SOURCE,"source_sha256":{f:hashlib.sha256(source(f)).hexdigest() for f in ["language_training","baselines","comparative_language_train"]},"native_semantics":"task CE uses untempered logits with a one-token causal label shift; native kd_sum uses 4 times teacher-to-student KL at T=2. Full vocabulary heads run on owned predictors; sums precede shared AdamW update. Mask and tile/role checks used fixed synthetic tensors; native checkpoint blocks were called without fitting any parameters.","unique_owned_targets_per_arm":32976,"documents_in_shared_tape":len({v[1] for v in allkeys}),"step_bins":bins,"fp64":check(torch.float64,native_l.tiled_token_sums),"fp32":check(torch.float32,native_l.tiled_token_sums)}
    (ROOT/"NATIVE_REDUCTION.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
    print(json.dumps(out))
