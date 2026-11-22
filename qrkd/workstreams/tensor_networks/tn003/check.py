"""Execute TN-003-v1 with a fixed one-thread CPU and independent reference paths."""
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"src"))
from qrkd import dense, mps, numerics

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
CFG = json.loads((ROOT/"research/protocols/TN-003-v1.json").read_text())
MODES = [("fidelity",1),("fidelity",2),("first_wire_hs",1)]


def bank(n, seed, name="float64"):
    rng = random.Random(seed+n)
    return torch.tensor([[rng.uniform(-.9,.9) for _ in range(2*n)] for _ in range(4)],
                        dtype=getattr(torch,name))


def expand(sites):
    full = sites[0][:,0,:,:]
    for a in sites[1:]:
        full = (full @ a.flatten(2)).reshape(len(a),-1,a.shape[-1])
    return full[:,:,0]


def literal(row,n,r):
    # Starter q0 is LSB. Reverse tensor axes into the MPS physical order.
    v = numerics.encode_state(row.tolist(),n,r)
    return torch.tensor(v,dtype=torch.complex128).reshape([2]*n).permute(
        list(reversed(range(n)))).reshape(-1).real


def analytic(features,pairs,measurement):
    n = features.shape[1]//2
    a,b = (features.reshape(len(features),2,n).sum(1)[indices] for indices in pairs.T)
    if measurement=="fidelity" or n==1:
        return torch.cos((a-b)/2).square().prod(1)
    return (1+torch.cos(a[:,0])*torch.cos(b[:,0])+torch.sin(a[:,0])*torch.sin(b[:,0])*
            torch.sin(a[:,1])*torch.sin(b[:,1]))/2


def parity(n,seed,dtype):
    x = bank(n,seed,dtype).requires_grad_()
    pairs = torch.tensor(CFG["pairs"])
    cot = x.new_tensor(CFG["cotangents"])
    tol = CFG["tolerances"][dtype]
    rows = []
    for measurement,r in MODES:
        spec = dense.KernelSpec(n,r,measurement)
        ref = dense.pair_values(x,pairs,spec).values
        refgrad, = torch.autograd.grad(ref,x,cot)
        for execution in ([mps.BACKEND,mps.FULL_BACKEND] if measurement=="fidelity" else [mps.BACKEND]):
            out = mps.pair_values(x,pairs,spec,execution)
            grad, = torch.autograd.grad(out.values,x,cot)
            value_error = (out.values-ref).abs().max().item()
            grad_error = (grad-refgrad).abs().max().item()
            assert value_error <= tol["value"] and grad_error<=tol["vjp"]
            sv = {"width":n,"seed":seed,"dtype":dtype,"measurement":measurement,"repetitions":r,
                  "execution":execution,"value_max_abs_error":value_error,"input_vjp_max_abs_error":grad_error,
                  "observed_bonds":out.metadata["allocated_internal_bonds"]}
            if r==1:
                closed = analytic(x,pairs,measurement)
                analytic_grad, = torch.autograd.grad(closed,x,cot)
                sv["analytic_value_max_abs_error"]=(out.values-closed).abs().max().item()
                sv["analytic_vjp_max_abs_error"]=(grad-analytic_grad).abs().max().item()
                assert sv["analytic_value_max_abs_error"]<=tol["value"] and sv["analytic_vjp_max_abs_error"]<=tol["vjp"]
            effective = r-int(not out.metadata["final_entangler_retained"])
            assert sv["observed_bonds"]==[1<<min(k,n-k,effective) for k in range(1,n)]
            rows.append(sv)
    return rows


def state_check(x,n,r,label):
    sites = mps.encode_state(x,n,r)
    full = expand(sites)
    oracle = torch.stack([literal(row.detach(),n,r) for row in x])
    state_error = (full-oracle).norm(dim=1).max().item()
    assert state_error<=CFG["state64_l2"]
    cuts=[]
    for k in range(1,n):
        spectra=torch.linalg.svdvals(full.detach().reshape(len(x),1<<k,-1))
        ranks=(spectra>1e-12).sum(1).tolist()
        allocated=sites[k-1].shape[-1]
        assert max(ranks)<=allocated<=1<<min(k,n-k,r)
        cut={"k":k,"allocated":allocated,"numeric_ranks":ranks}
        if label!="seeded":
            cut["singular_values"]=spectra.tolist()
        cuts.append(cut)
    return {"case":label,"n":n,"r":r,"state_l2_max_error":state_error,"cuts":cuts}


def degenerate_case(label,angles,n,r):
    x=torch.tensor([angles,[.13*(j+1)/(n+1) for j in range(n)]],dtype=torch.float64,requires_grad=True)
    state=state_check(x,n,r,label)
    full=expand(mps.encode_state(x,n,r))
    prob=(full[0]*full[1]).sum().square()
    grad,=torch.autograd.grad(prob,x)
    direction=x.new_tensor([[1/(j+1) for j in range(n)],[(-1)**j/(j+2) for j in range(n)]])
    step=CFG["finite_diff_step"]
    def oracle(sign):
        data=(x.detach()+sign*step*direction).tolist()
        return numerics.fidelity_kernel(data[0],data[1],n,r)
    fd=(oracle(1)-oracle(-1))/(2*step)
    actual=(grad*direction).sum().item()
    err=abs(actual-fd)
    assert torch.isfinite(grad).all() and err<=CFG["deep_directional_atol"]
    state.update(directional_derivative=actual,dense_independent_central_difference=fd,gradient_abs_error=err)
    return state


def train(dtype,measurement,r):
    x=bank(4,3559,dtype)
    # Fixed small trainable two-layer network. Reuse the identical initialization on both branches.
    target=bank(4,3571,dtype).requires_grad_()
    pairs=torch.tensor(CFG["pairs"])
    spec=dense.KernelSpec(4,r,measurement)
    outside=dense.pair_values(target.detach(),pairs,spec).values
    workers=[]
    for backend in [dense,mps]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4421)
            model=torch.nn.Sequential(torch.nn.Linear(8,6,dtype=x.dtype),torch.nn.Tanh(),
                                      torch.nn.Linear(6,8,dtype=x.dtype))
        opt=torch.optim.SGD(model.parameters(),lr=.075)
        before=torch.cat([p.detach().flatten() for p in model.parameters()])
        pred=backend.pair_values(model(x),pairs,spec).values
        loss=torch.nn.functional.huber_loss(pred,outside,delta=1,reduction="mean")
        loss.backward()
        gradients=torch.cat([p.grad.flatten() for p in model.parameters()])
        opt.step()
        after=torch.cat([p.detach().flatten() for p in model.parameters()])
        workers.append((loss.item(),gradients,after,before))
    (ld,gd,wd,bd),(lm,gm,wm,bm)=workers
    result={"dtype":dtype,"measurement":measurement,"r":r,"parameters":len(gm),"loss":lm,
            "loss_abs_error":abs(lm-ld),"gradient_max_abs_error":(gd-gm).abs().max().item(),
            "post_sgd_weight_max_abs_error":(wd-wm).abs().max().item(),"step_l2":(wm-bm).norm().item(),
            "teacher_gradient_absent":target.grad is None}
    tol=CFG["tolerances"][dtype]
    assert torch.equal(bd,bm) and target.grad is None and result["step_l2"]>1e-6
    assert result["loss_abs_error"]<=tol["value"] and result["gradient_max_abs_error"]<=tol["vjp"]
    assert result["post_sgd_weight_max_abs_error"]<=tol["weight_update"]
    return result


def scaling(n,r):
    x=bank(n,229)
    pairs=torch.tensor(CFG["pairs"])
    coeff=x.new_tensor(CFG["cotangents"])
    spec=mps.KernelSpec(n,r,"fidelity")
    samples=[]
    for _ in range(4):
        probe=x.detach().requires_grad_()
        t=time.perf_counter_ns()
        result=mps.pair_values(probe,pairs,spec)
        g,=torch.autograd.grad(result.values,probe,coeff)
        samples.append((time.perf_counter_ns()-t)/1e9)
        assert torch.isfinite(g).all() and torch.isfinite(result.values).all()
    return {"n":n,"r":r,"batch_rows":len(x),"raw_width":x.shape[1],"pair_count":len(pairs),
            "warmup_seconds":samples[0],"wall_seconds_forward_plus_vjp":samples[1:],
            "median_seconds":statistics.median(samples[1:]),"site_logical_bytes":result.metadata["site_tensor_logical_bytes"],
            "max_allocated_bond":max(result.metadata["allocated_internal_bonds"],default=1),
            "gradient_norm":g.norm().item(),"final_entangler_retained":result.metadata["final_entangler_retained"]}


def main():
    comparisons=[item for dtype in CFG["tolerances"] for n in CFG["widths"] for seed in CFG["seeds"]
                 for item in parity(n,seed,dtype)]
    states=[]
    for n in CFG["widths"]:
        for seed in CFG["seeds"]:
            for r in [1,2]:
                state=state_check(bank(n,seed),n,r,"seeded")
                state["seed"]=seed
                states.append(state)
    special=[degenerate_case("bell",[math.pi/2,0.],2,1),
             degenerate_case("near_equal",[math.pi/2+1e-10,0.],2,1),
             degenerate_case("product",[0.]*6,6,4),
             degenerate_case("near_product",[1e-10,0.,0.,0.,0.,0.],6,4)]
    for r in CFG["diagnostic_only_depths"]:
        special.append(degenerate_case("tied_rational",[2*math.atan((j+1)/(j+2)) for j in range(6)],6,r))
    return {"protocol":CFG["id"],"capabilities":mps.capabilities(),"comparisons":comparisons,
            "seeded_states":states,"spectrum_stress":special,
            "student_updates":[train(d,m,r) for d in CFG["tolerances"] for m,r in MODES],
            "fixed_depth_scaling":[scaling(n,r) for r in [1,2] for n in [4,16,32,64,96]]}


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
