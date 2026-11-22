"""Independent R2 route, raw-input and native Huber witnesses with synthetic hidden rows."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"workstreams"/"classical_baselines"/"language_complexity_review"))
from check import state, shifts
sys.path.insert(0,str(ROOT/"src"))
from qrkd import analytic, baselines, dense
from qrkd.comparative_relations import prepare_rows
from qrkd.features import TokenKey, token_features

NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
SIGNED = "887a3160f0d2bb85e6d1c635fc97f1a04da85102"
GPU = "b37aacd48f5e233efd6f5584a00905dde00c9776"
KEYS = tuple(TokenKey("one", "synthetic", i, i) for i in range(4))
PAIRS = ((0,1),(1,2),(0,1),(2,3))
STRESS_PAIRS = (*PAIRS,(1,0),(2,2))
SPEC = dense.KernelSpec(4,2,"fidelity")


def blob(commit, path):
    return subprocess.check_output(["git","show",f"{commit}:{path}"], cwd=ROOT)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def independent(raw, pairs):
    raw = raw.detach().double().numpy()
    b = raw.shape[1]//32
    grouping = (np.arange(raw.shape[1])//b)%4
    scale = 1/(b*math.sqrt(32))
    a = np.array([[math.fsum(row[grouping==q])*scale for q in range(4)] for row in raw])
    values = []
    jac = np.zeros((len(pairs),*raw.shape))
    for idx,(i,j) in enumerate(pairs):
        inputs = [np.tile(a[row],(2,1)) for row in (i,j)]
        psi = [state(x) for x in inputs]
        values.append((psi[0]@psi[1])**2)
        for q in range(4):
            jac[idx,i,grouping==q] += shifts(*inputs,q,0)*scale
            jac[idx,j,grouping==q] += shifts(*inputs,q,1)*scale
    return np.array(values),jac


def values(raw, pairs, backend):
    adapted = token_features(raw[None], [KEYS], layer="ln_f").values
    normalized = prepare_rows(adapted,1)
    return backend.pair_values(normalized,pairs,SPEC).values


def error_abs(x,y):
    return np.max(abs(x.detach().double().numpy()-y)).item()


def replay(dtype, pairs):
    gen = torch.Generator().manual_seed(23593)
    s = torch.randn((4,384), generator=gen).to(dtype)*.4
    t = torch.randn((4,768), generator=gen).to(dtype)*.5
    for raw in (s,t):
        groups = torch.arange(raw.shape[-1])//(raw.shape[-1]//32) % 4
        row = torch.arange(4, dtype=dtype)[:,None]
        raw.add_(torch.sin(row*.35 + groups[None,:]*.8 + float(raw.shape[-1])/900))
        raw.requires_grad_()
    s_values,s_jac = independent(s,pairs)
    t_values,t_jac = independent(t,pairs)
    signed = np.linspace(-.7,.9,len(pairs))
    table = {}
    precision = (3e-6,3e-7) if dtype==torch.float32 else (1e-11,1e-11)
    index = torch.tensor(pairs,dtype=torch.long)
    for name,backend in (("dense",dense),("transfer",analytic)):
        sv,tv = (values(raw,index,backend) for raw in (s,t))
        assert torch.equal(sv[0],sv[2]) and torch.equal(tv[0],tv[2])
        for vec in (sv,tv):
            assert (vec >= -precision[0]).all() and (vec <= 1+precision[0]).all()
        if len(pairs) > 4:
            assert abs(sv[0].item()-sv[4].item()) < precision[0]
            assert abs(sv[5].item()-1) < precision[0]
            self_grad, = torch.autograd.grad(sv[5],s,retain_graph=True)
            assert self_grad.abs().max().item() < precision[1]
        signs = torch.tensor(signed,dtype=dtype)
        sg,tg = (torch.autograd.grad(v@signs, raw, retain_graph=True)[0] for v,raw in ((sv,s),(tv,t)))
        score_err = max(error_abs(sv,s_values),error_abs(tv,t_values))
        signed_error = max(error_abs(sg,np.einsum("p,prd->rd",signed,s_jac)),
                           error_abs(tg,np.einsum("p,prd->rd",signed,t_jac)))
        assert score_err <= precision[0] and signed_error <= precision[1]
        row = {"max_joint_role_score_error":score_err,"max_signed_raw_role_vjp_error":signed_error,"huber":{}}
        residuals = s_values-t_values
        clipped = np.clip(residuals,-1,1)
        for coefficient in (.025,4):
            term = coefficient*baselines.relation_loss(sv,tv,delta=1.)
            live,teacher_grad = torch.autograd.grad(term,(s,t),allow_unused=True,retain_graph=True)
            assert teacher_grad is None and torch.count_nonzero(live) > 0
            expected = coefficient*np.einsum("p,prd->rd",clipped/len(pairs),s_jac)
            want = coefficient*math.fsum(.5*clipped**2+abs(residuals)-abs(clipped))/len(pairs)
            err = error_abs(live,expected)
            re = np.linalg.norm(live.double().detach().numpy()-expected)/np.linalg.norm(expected)
            assert err <= precision[1]*max(1,coefficient/.025) and re <= 2e-4
            assert abs(term.item()-want) <= precision[0]*max(1,coefficient/.025)
            row["huber"][str(coefficient)] = {"weighted_loss":term.item(),"reference_loss":want,
                                            "raw_gradient_abs_error":err,"raw_gradient_relative_l2":re.item()}
        table[name] = row
    return table


def loss_readiness():
    # A single nonzero angle on the last wire leaves all staircase controls zero.
    a = np.zeros((2,4)); b = np.zeros((2,4))
    a[:,3] = .43; b[:,3] = -.11
    expected = -math.sin(2*(.43+.11))
    correct = shifts(a,b,3,0)
    x,y = a.copy(),a.copy()
    x[:,3] += math.pi/2
    y[:,3] -= math.pi/2
    ignored_tie = ((state(x)@state(b))**2-(state(y)@state(b))**2)/2
    assert abs(correct-expected) < 1e-12 and abs(ignored_tie) < 1e-12
    a = np.array([[.63,-.21,.35,.66]]*2); b = np.array([[-.31,.48,-.28,-.19]]*2)
    exact = (state(a)@state(b))**2
    wrong = np.prod(np.cos(a[0]-b[0])**2)
    assert abs(exact-wrong) > .01
    return {"two_layer_simultaneous_shift_incorrect":float(ignored_tie),
            "tied_derivative_occurrence_sum":correct,
            "interior_staircase_removed_wrong_value":float(wrong),"literal_two_block_value":float(exact)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    bindings = {}
    for name in ("analytic","dense","features","baselines"):
        file = f"src/qrkd/{name}.py"
        bytes_ = blob(NATIVE,file)
        assert (ROOT/file).read_bytes().replace(b"\r\n",b"\n") == bytes_
        bindings[file] = sha(bytes_)
    for commit,path in ((SIGNED,"CPU_REVIEW.json"),(SIGNED,"jacobian.json"),(GPU,"GPU_REVIEW.json")):
        name = "workstreams/reviewer/language_efficiency/"+path
        bindings[name] = sha(blob(commit,name))
    result = {"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT).decode().strip(),
              "exact_source_bindings":bindings,"fixtures":{},"controls":loss_readiness(),
              "model_fits":0,"device_calls":0,"data_loads":0}
    for dtype in (torch.float32,torch.float64):
        result["fixtures"][str(dtype)] = {"native_order":replay(dtype,PAIRS),"reverse_repeat_self":replay(dtype,STRESS_PAIRS)}
    with args.output.open("x",encoding="utf-8") as stream:
        stream.write(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print("Independent R2 raw hidden route and failure witnesses passed.", args.output)


if __name__ == "__main__":
    main()
