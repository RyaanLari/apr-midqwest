"""Independently check fitted R1 planning under reversed physical teacher storage."""
import io
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch

from jacobian import P0, SAMPLE, SAMPLE_DIR, blob, digest, error, reference

CANDIDATE = "74367927b174794e96e7dfe74366fb054a8b4b71"
FILE = "workstreams/classical_baselines/language_efficiency/r1.py"

def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = blob(CANDIDATE,FILE)
    module = types.ModuleType("reviewed_r1_plan")
    sys.modules[module.__name__] = module
    exec(compile(source,FILE,"exec"),module.__dict__)
    sample = blob(SAMPLE,SAMPLE_DIR+"fit_hidden.npz")
    with np.load(io.BytesIO(sample),allow_pickle=False) as pack:
        student, teacher = pack["student"],pack["teacher"]
    ke = json.loads(blob(SAMPLE,SAMPLE_DIR+"evidence.json"))["keys"]
    keys = tuple((r["sample_id"],r["offset"],r["token_id"]) for r in ke)
    signed = np.linspace(-.7,.9,len(P0))
    ks,grad = reference(student,P0,1)
    kt,teacher_grad = reference(teacher,P0,1)
    order = [2,0,3,1]
    ordered = [(keys[i],keys[j]) for i,j in P0]
    plan = module.prepare_pairs(keys,[keys[i] for i in order],ordered,"cpu")
    results = []
    for mode in ("bins","wire"):
        for dtype in (torch.float32,torch.float64):
            s = torch.tensor(student,dtype=dtype,requires_grad=True)
            t = torch.tensor(teacher[order],dtype=dtype,requires_grad=True)
            v = module.values(s,plan.student,grouping=mode)
            tv = module.values(t,plan.teacher,grouping=mode)
            sg = torch.autograd.grad(v,s,torch.tensor(signed,dtype=dtype))[0]
            tg = torch.autograd.grad(tv,t,torch.tensor(signed,dtype=dtype))[0]
            loss = module.weighted_loss(s,t,plan,grouping=mode)
            live, fixed = torch.autograd.grad(loss,(s,t),allow_unused=True)
            cov = .025*np.clip(ks-kt,-1,1)/len(P0)
            checks = {"student_scores":error(v.detach().numpy(),ks),"teacher_scores":error(tv.detach().numpy(),kt),
                "student_signed":error(sg.numpy(),np.einsum("p,pid->id",signed,grad)),
                "teacher_signed_physical_order":error(tg.numpy(),np.einsum("p,pid->id",signed,teacher_grad)[order]),
                "weighted_student_gradient":error(live.numpy(),np.einsum("p,pid->id",cov,grad)),
                "weighted_huber":error(loss.detach().numpy(),.025*np.mean((ks-kt)**2)/2)}
            assert fixed is None and live.norm().item()>0
            for key,m in checks.items():
                tol=(1e-11 if dtype==torch.float64 else 3e-6 if key.endswith("scores") or key=="weighted_huber" else 3e-7)
                assert m["absolute_max"]<=tol
            results.append({"grouping":mode,"dtype":str(dtype),"teacher_training_gradient_absent":fixed is None,"checks":checks})
    wrong = module.prepare_pairs(keys,keys,ordered,"cpu")
    t = torch.tensor(teacher[order],dtype=torch.float64)
    wrong_values = module.values(t,wrong.teacher).numpy()
    invalid = {"wrong_order_unbound_max_error":float(np.max(abs(wrong_values-kt)))}
    assert invalid["wrong_order_unbound_max_error"]>1e-4
    try:
        module.prepare_pairs(keys,[keys[0]]*4,ordered,"cpu")
    except ValueError:
        invalid["reject_duplicate_semantic_keys"]=True
    else:
        raise AssertionError("duplicate physical teacher IDs accepted")
    return {"source":CANDIDATE,"source_sha256":digest(source),"sample_sha256":digest(sample),
            "rebinding":order,"controls":invalid,"cases":results}

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
