"""Deterministic REF-001 checks against the independent complex statevector oracle."""
import json
import math
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qrkd import dense, features, numerics

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
CFG = json.loads((ROOT / "research/protocols/REF-001-v1.json").read_text())
MODES = [("fidelity",1), ("fidelity",2), ("first_wire_hs",1)]


def oracle(rows, pairs, spec):
    full = [numerics.encode_state(row, spec.n_qubits, spec.repetitions) for row in rows]
    if spec.measurement == "fidelity":
        return [numerics.fidelity(full[i],full[j]) for i,j in pairs]
    reduced = [numerics.reduced_density(s,qubit=0) for s in full]
    return [numerics.density_overlap(reduced[i],reduced[j]) for i,j in pairs]


def random_checks(n, seed, dtype_name):
    tol = CFG["tolerances"][dtype_name]
    dtype = getattr(torch,dtype_name)
    rng = random.Random(seed+n)
    rows = [[rng.uniform(-1.1,1.1) for _ in range(2*n)] for _ in range(4)]
    x = torch.tensor(rows,dtype=dtype,requires_grad=True)
    pairs = torch.tensor(CFG["pairs"])
    coeff = x.new_tensor(CFG["cotangents"])
    dirs = [[rng.uniform(-1,1) for _ in row] for row in rows]
    direction = torch.tensor(dirs,dtype=dtype)
    rounded = x.detach().double()       # Center both oracles at the same representable input.
    grid = torch.cartesian_prod(torch.arange(4),torch.arange(4))
    results = []
    for measurement,r in MODES:
        spec = dense.KernelSpec(n,r,measurement)
        pair = dense.pair_values(x,pairs,spec)
        ref = oracle(rounded.tolist(),CFG["pairs"],spec)
        err = max(abs(a-b) for a,b in zip(pair.values.tolist(),ref))
        vjp = dense.input_vjp(x,pairs,coeff,spec)
        live, = torch.autograd.grad((coeff*pair.values).sum(),x)
        live_gap = (live-vjp).abs().max().item()
        step = CFG["finite_difference_step"]
        scaled = direction.double()*step
        plus = oracle((rounded+scaled).tolist(),CFG["pairs"],spec)
        minus = oracle((rounded-scaled).tolist(),CFG["pairs"],spec)
        expected = sum(c*(a-b) for c,a,b in zip(coeff.tolist(),plus,minus))/(2*step)
        grad_gap = abs((vjp.double()*direction.double()).sum().item()-expected)
        gram = dense.pair_values(x,grid,spec).values.reshape(4,4).detach().double()
        asym = (gram-gram.T).abs().max().item()
        eigmin = torch.linalg.eigvalsh(gram)[0].item()
        refdiag = oracle(rounded.tolist(),[(i,i) for i in range(4)],spec)
        diag_gap = max(abs(a-b) for a,b in zip(gram.diag().tolist(),refdiag))
        assert err <= tol["value"] and diag_gap <= tol["value"] and asym <= tol["value"]
        assert live_gap <= tol["gradient"] and grad_gap <= tol["gradient"] and eigmin >= -tol["psd"]
        item = {"n":n,"r":r,"measurement":measurement,"seed":seed,"dtype":dtype_name,
                "value_max_abs_error":err,"directional_gradient_abs_error":grad_gap,
                "diagnostic_live_vjp_max_abs_error":live_gap,"diag_max_abs_error":diag_gap,
                "symmetry_max_abs_error":asym,"minimum_gram_eigenvalue":eigmin}
        if n == 1:
            angles = rounded.sum(1).tolist()
            expected_vjp = [0.0]*len(angles)
            analytic_values = []
            for (i,j),c in zip(CFG["pairs"],coeff.tolist()):
                difference = r*(angles[i]-angles[j])
                analytic_values.append(math.cos(difference/2)**2)
                part = -.5*c*r*math.sin(difference)
                expected_vjp[i] += part
                expected_vjp[j] -= part
            analytic_gap = max(abs(v-expected_vjp[i]) for i,row in enumerate(vjp.tolist()) for v in row)
            analytic_val_gap = max(abs(z-t) for z,t in zip(pair.values.tolist(),analytic_values))
            assert analytic_gap <= tol["gradient"] and analytic_val_gap <= tol["value"]
            item.update(one_wire_analytic_vjp_error=analytic_gap,one_wire_analytic_value_error=analytic_val_gap)
        results.append(item)
    return results


def training_check(spec):
    # Physical order (B,C,A) and (C,A,B); group banks use their own plans.
    t_raw = [[.7,.1],[-.35,.2],[.1,-.9]]
    s_raw = [[.6,-.4,.9,.3],[.3,.7,-.2,.2],[-.4,.1,.2,-.8]]
    labels = {k:features.ImageKey(k,"view-fixed") for k in "ABC"}
    teacher = torch.tensor(t_raw,dtype=torch.float64,requires_grad=True)
    student = torch.tensor(s_raw,dtype=torch.float64)
    w0,lr=.8,.125

    def bank(z, order, plan, layer):
        return features.image_features(z[:,:,None,None],[labels[k] for k in order],
                   [[labels[k]] for k in plan],layer=layer,grid_id="cell")
    tb = bank(teacher,"BCA","CBA","T")
    catalog = tuple(features.GroupKey((labels[k],)) for k in "ABC")
    canonical_pairs = [(2,0),(1,2),(0,1),(1,2),(2,2),(2,1)]
    semantic = features.indexed_pairs(catalog,canonical_pairs)

    def observed(detach):
        weight = torch.nn.Parameter(torch.tensor(w0,dtype=torch.float64))
        opt = torch.optim.SGD([weight],lr=lr)
        sb = bank(student*weight,"CAB","BAC","S")
        grouped = features.pair_features(tb,sb,semantic)
        kt = dense.pair_values(tb.values.detach(),grouped.teacher_indices,spec).values
        ks = dense.pair_values(sb.values,grouped.student_indices,spec).values
        if detach:
            ks = ks.detach()+0*weight
        loss = torch.nn.functional.huber_loss(ks,kt,reduction="mean",delta=1.)
        loss.backward()
        grad = weight.grad.item()
        opt.step()
        return loss.item(), grad, weight.item()

    # Rebuild the same canonical endpoint order from the literal raw [A,B,C] data.
    t_canonical = [t_raw[2],t_raw[0],t_raw[1]]
    s_canonical = [s_raw[1],s_raw[2],s_raw[0]]
    target = oracle(t_canonical,canonical_pairs,spec)
    def objective(w):
        estimate = oracle([[w*z for z in row] for row in s_canonical],canonical_pairs,spec)
        residual = [abs(k-t) for k,t in zip(estimate,target)]
        return sum(.5*z*z if z<=1 else z-.5 for z in residual)/len(residual)
    step = CFG["finite_difference_step"]
    expected = (objective(w0+step)-objective(w0-step))/(2*step)
    loss,grad,updated = observed(False)
    broken = observed(True)
    assert abs(loss-objective(w0)) <= CFG["tolerances"]["float64"]["value"]
    assert abs(grad-expected) <= CFG["tolerances"]["float64"]["gradient"]
    assert abs(updated-(w0-lr*expected)) <= lr*CFG["tolerances"]["float64"]["gradient"]
    assert teacher.grad is None and abs(grad)>1e-5 and updated!=w0
    assert broken[1]==0. and broken[2]==w0 and abs(broken[1]-expected)>1e-5
    return {"spec":spec.__dict__, "loss":loss,"student_gradient":grad,"oracle_gradient":expected,
            "observed_next_weight":updated,"expected_next_weight":w0-lr*expected,
            "teacher_gradient_absent":teacher.grad is None,
            "detached_control":{"student_gradient":broken[1],"next_weight":broken[2],"rejected":True}}


def main():
    grid = [row for n in CFG["widths"] for seed in CFG["seeds"] for d in CFG["tolerances"]
            for row in random_checks(n,seed,d)]
    trainings = [training_check(dense.KernelSpec(2,r,m)) for m,r in MODES]
    spec = dense.KernelSpec(2,1,"first_wire_hs")
    x = torch.tensor([[math.pi/2,0],[0,0]],dtype=torch.float64)
    diagonal = dense.pair_values(x,torch.tensor([[0,0],[1,1],[0,0]]),spec)
    assert max(abs(z-e) for z,e in zip(diagonal.values.tolist(),[.5,1,.5])) < 3e-13
    return {"protocol":CFG["id"],"capabilities":dense.capabilities(),"comparisons":grid,
            "training_checks":trainings,"projected_example_values":diagonal.values.tolist(),
            "example_structural_cost":diagonal.metadata}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
