"""Portable, fit-only verification of the two frozen native backends on saved real rows."""
import json
import statistics
import time
from pathlib import Path

from check import HERE, RUNNER, analytic, blob, np, prepare_rows, psutil, sha, token_features, TokenKey, torch
from qrkd.comparative_relations import _values


def main():
    begin=time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    z=json.loads((HERE/"evidence.json").read_bytes())
    assert sha((HERE/"fit_hidden.npz").read_bytes())==z["npz_sha256"]
    with np.load(HERE/"fit_hidden.npz",allow_pickle=False) as f:
        raw={k:torch.from_numpy(f[k].copy()) for k in ("student","teacher")}
    assert all(sha(v.numpy().tobytes())==z["hidden_sha256"][k] for k,v in raw.items())
    keys=[TokenKey(**k) for k in z["keys"]]
    pp=z["pairs"]
    p=torch.tensor(pp,dtype=torch.long)
    definitions=json.loads(blob("configs/experiments/base002_registration.json"))["losses"]
    assert definitions["huber_delta"]==1
    backends=("dense_fidelity_r1","trig_r1")
    weights=np.array(z["signed_weights"])
    result=[]
    def values(role,family,dtype):
        a=raw[role].to(dtype).detach().requires_grad_()
        rows=token_features(a[None],[keys],layer="ln_f").values
        return a,_values(prepare_rows(rows,1),p,family,{},role,definitions,4)
    def signed(family):
        a,v=values("student",family,torch.float64)
        return v,torch.autograd.grad(v @ torch.from_numpy(weights),a)[0]
    for dtype in (torch.float32,torch.float64):
        for family in backends:
            calls={}
            errors={}
            for role in ("student","teacher"):
                a,v=values(role,family,dtype)
                sv,jac=analytic(raw[role].double().numpy(),pp,1)
                g=torch.autograd.grad(v @ torch.tensor(weights,dtype=dtype),a,retain_graph=True)[0]
                ve=float(np.max(abs(v.detach().double().numpy()-sv)))
                ge=float(np.max(abs(g.double().numpy()-np.einsum("p,pnd->nd",weights,jac))))
                tol,gtol=(1e-11,1e-11) if dtype==torch.float64 else (3e-6,3e-7)
                assert ve<=tol and ge<=gtol
                errors[role]={"max_pair_value_abs_error":ve,"max_signed_raw_vjp_abs_error":ge}
                calls[role]=a,v,sv,jac
            s,sv,ss,sj=calls["student"]; t,tv,ts,_=calls["teacher"]
            loss=.025*torch.nn.functional.huber_loss(sv,tv.detach(),delta=1)
            sg,tg=torch.autograd.grad(loss,(s,t),allow_unused=True)
            assert tg is None
            ref=.025*np.einsum("p,pnd->nd",np.clip(ss-ts,-1,1)/len(pp),sj)
            assert np.max(abs(sg.double().numpy()-ref))<=gtol
            expected=.025*float(np.mean(.5*(ss-ts)**2))
            assert abs(loss.item()-expected)<=tol
            result.append({"backend":family,"dtype":str(dtype),"role_checks":errors,"weighted_huber":loss.item(),
                "weighted_huber_abs_error":abs(loss.item()-expected),"max_weighted_student_raw_gradient_error":
                float(np.max(abs(sg.double().numpy()-ref))),"detached_teacher":True,"value_tolerance":tol,"gradient_tolerance":gtol})
    # Time the same student hidden->pooled->four values->signed VJP, alternating order.
    for name in backends:
        signed(name)
    elapsed={k:[] for k in backends}
    for i in range(10):
        for k in (backends if i%2==0 else backends[::-1]):
            t=time.perf_counter()
            for _ in range(32):
                signed(k)
            elapsed[k].append((time.perf_counter()-t)/32)
    out={"runner":RUNNER,"student_hidden_sha256":z["hidden_sha256"]["student"],"teacher_hidden_sha256":z["hidden_sha256"]["teacher"],
         "source_receipt_sha256":sha((HERE/"evidence.json").read_bytes()),"measurements":result,
         "cpu_seconds_per_four_pair_vjp":{k:{"batch_means":v,"median":statistics.median(v)} for k,v in elapsed.items()},
         "timing_design":"One untimed warmup per backend, then ten alternating-order blocks of 32 complete float64 four-pair student forward/raw-hidden VJP calls per backend; host wall seconds.",
         "affinity":psutil.Process().cpu_affinity(),"computation_wall_s":time.perf_counter()-begin}
    (HERE/"native_replay.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
    print("native replays passed",[(k,v["median"]) for k,v in out["cpu_seconds_per_four_pair_vjp"].items()])


if __name__=="__main__":
    main()
