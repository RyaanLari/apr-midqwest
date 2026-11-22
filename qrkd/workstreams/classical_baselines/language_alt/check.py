"""Measure native R1 versus grouped Gaussian on frozen fit-only real hidden rows."""
import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "workstreams" / "classical_baselines"
sys.path[:0] = [str(ROOT / "src"), str(PACKAGE / "language_gradient")]
from replay import (NATIVE, SEEDS, _hidden, collate, digest, git, load_slot, make_student, model_digest,
                    setup, sha, write)
from qrkd import baselines
from qrkd.comparative_language_train import _banks
from qrkd.comparative_relations import prepare_rows
from qrkd.features import TokenKey, token_features

import comparator

M1 = "499ef38"
M1_DIR = "workstreams/tensor_networks/milestone1"
SOURCE = "508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7"
PAIRS = ((0,1),(1,2),(0,1),(2,3))
SIGNED = np.linspace(-.7,.9,len(PAIRS))
LAMBDA = .025
THRESHOLD = 1e-12
RHO = .5
NATIVE_SPEC = baselines.KernelSpec("trig_r1", n_qubits=4)


def array_sha(x):
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def vector_stats(ref, alt):
    x = ref.detach().double().reshape(-1) if isinstance(ref, torch.Tensor) else torch.from_numpy(ref.ravel()).double()
    y = alt.detach().double().reshape(-1) if isinstance(alt, torch.Tensor) else torch.from_numpy(alt.ravel()).double()
    n = torch.linalg.vector_norm(x).item()
    m = torch.linalg.vector_norm(y).item()
    d = torch.linalg.vector_norm(y-x).item()
    dot = torch.dot(x,y).item()
    return {"reference_l2": n, "candidate_l2": m, "signed_dot": dot,
            "difference_l2": d, "difference_max_abs": (y-x).abs().max().item(),
            "relative_difference_l2": d/n if n > THRESHOLD else None,
            "candidate_reference_norm_ratio": m/n if n > THRESHOLD else None,
            "cosine": max(-1.,min(1.,dot/(n*m))) if min(n,m) > THRESHOLD else None,
            "reference_nonzero": int(torch.count_nonzero(x)), "candidate_nonzero": int(torch.count_nonzero(y))}


def frozen():
    data = git("show",f"{M1}:{M1_DIR}/fit_hidden.npz")
    meta = git("show",f"{M1}:{M1_DIR}/evidence.json")
    rec = json.loads(meta)
    assert hashlib.sha256(data).hexdigest() == rec["npz_sha256"] == SOURCE
    assert tuple(map(tuple, rec["pairs"])) == PAIRS and rec["window"]["document_id"].startswith("wikitext2:train:")
    with np.load(BytesIO(data), allow_pickle=False) as features:
        s,t = (torch.from_numpy(features[role].copy()) for role in ("student", "teacher"))
    assert s.shape == (4,384) and t.shape == (4,768)
    assert array_sha(s) == rec["hidden_sha256"]["student"] and array_sha(t) == rec["hidden_sha256"]["teacher"]
    keys = tuple(TokenKey(**key) for key in rec["keys"])
    return s,t,keys,{"source_commit": git("rev-parse", M1).decode().strip(), "seed": SEEDS[0],
                     "weights": "hash-verified initialized student", "window": rec["window"],
                     "fit_packet_sha256": SOURCE, "fit_packet_record_sha256": hashlib.sha256(meta).hexdigest()}


def native_values(rows, pairs):
    return baselines.kernel_values(prepare_rows(rows, 1.0), pairs, NATIVE_SPEC)


def bins(raw, keys):
    return token_features(raw[None], [keys], layer="ln_f").values


def native_loss(s, t, si, ti):
    return baselines.relation_loss(native_values(s,si),native_values(t.detach(),ti),delta=1.)


def raw_oracle(raw):
    a = raw.detach().double().numpy()
    width = a.shape[-1]
    bin_width = width//32
    wire = np.arange(width)//bin_width % 4
    coeff = 1/(bin_width*math.sqrt(32))
    theta = np.array([[math.fsum(row[wire==q])*coeff for q in range(4)] for row in a])
    d = np.array([theta[i]-theta[j] for i,j in PAIRS])
    trig_term = np.cos(d/2)**2
    trig = np.prod(trig_term, axis=-1)
    rbf = np.exp(-.25*np.sum(d*d,axis=-1))
    rbf_partial = -.5*d*rbf[:,None]
    trig_partial = np.stack([-.5*np.sin(d[:,q])*np.prod(trig_term[:,np.arange(4)!=q],axis=-1)
                             for q in range(4)], axis=-1)
    def backward(derivatives, weights):
        adjoints = np.zeros_like(theta)
        for k,(i,j) in enumerate(PAIRS):
            value = weights[k]*derivatives[k]
            adjoints[i] += value
            adjoints[j] -= value
        return adjoints[:,wire]*coeff
    return {"angle_differences": d,"trig":trig,"gaussian":rbf,
            "grad_trig": lambda weights: backward(trig_partial,weights),
            "grad_gaussian": lambda weights: backward(rbf_partial,weights)}


def check_precision(s, t, keys, ref, dtype):
    s,t = (x.detach().to(dtype).requires_grad_() for x in (s,t))
    p = torch.tensor(PAIRS,dtype=torch.long)
    sr,tr = bins(s,keys),bins(t,keys)
    tolerance = (3e-6,3e-7) if dtype == torch.float32 else (1e-11,1e-11)
    records = {}
    for method, value, loss in (("trig",native_values,native_loss),("gaussian",comparator.pair_values,comparator.relation_term)):
        errors = {}
        for role,raw,rows in (("student",s,sr),("teacher_diagnostic",t,tr)):
            z = value(rows,p)
            (g,) = torch.autograd.grad(z @ torch.tensor(SIGNED,dtype=dtype), raw, retain_graph=True)
            oracle = ref["student" if role == "student" else "teacher"]
            v_err = float(np.max(abs(z.detach().double().numpy()-oracle[method])))
            g_err = float(np.max(abs(g.double().numpy()-oracle[f"grad_{method}"](SIGNED))))
            assert v_err <= tolerance[0] and g_err <= tolerance[1] and z[0] == z[2]
            errors[role] = {"max_score_abs_error": v_err, "max_signed_raw_vjp_abs_error": g_err}
        out = LAMBDA*loss(sr,tr,p,p)
        gs,gt = torch.autograd.grad(out,(s,t),allow_unused=True,retain_graph=True)
        expected = ref["weighted_gradients"][method]
        g_err = float(np.max(abs(gs.double().numpy()-expected)))
        l_err = abs(out.item()-ref["weighted_losses"][method])
        assert l_err <= tolerance[0] and g_err <= tolerance[1] and gt is None
        # Native code resolves student and teacher order separately at the semantic boundary.
        index = torch.tensor([3,1,0,2],dtype=torch.long)
        repl = loss(sr,tr[index],p,torch.argsort(index)[p])
        (rg,) = torch.autograd.grad(LAMBDA*repl,s,retain_graph=True)
        assert torch.equal(out,LAMBDA*repl) and torch.equal(gs,rg)
        records[method] = {"oracle_parity": errors, "weighted_huber": out.item(),
                           "weighted_huber_max_raw_gradient_abs_error":g_err,"teacher_detached": True,
                           "stable_under_semantic_reindexing": True, "gradient": gs}
    result = vector_stats(records["trig"].pop("gradient"),records["gaussian"].pop("gradient"))
    return {"value_gradient_atol": tolerance,"finite_precision_weighted_gradient_comparison":result, "methods":records}


def fixture(s,t,keys):
    student,teacher = raw_oracle(s),raw_oracle(t)
    ref = {"student": student, "teacher": teacher, "weighted_gradients": {}, "weighted_losses": {}}
    per_role = {}
    for role,o in (("student",student),("teacher",teacher)):
        d = o["angle_differences"]
        gap = o["gaussian"]-o["trig"]
        lead = o["gaussian"]*np.sum(d**4,axis=-1)/96
        log_gap = -np.sum(np.log(np.cos(d/2)**2),axis=-1)-np.sum(d*d,axis=-1)/4 if np.max(abs(d)) < math.pi else None
        bounds = bool(log_gap is not None and np.all(log_gap >= np.sum(d**4,axis=-1)/96-1e-13) and
                      np.all(log_gap <= np.sum(d**4,axis=-1)/(96*np.cos(np.max(abs(d))/2)**4)+1e-13))
        per_role[role] = {
            "angle_differences":d.tolist(),"max_abs_angle":float(np.max(abs(d))),
            "edge_l2_angles":np.linalg.norm(d,axis=-1).tolist(),"within_prespecified_small_angle_domain":bool(np.max(abs(d)) <= RHO),
            "r1_scores":o["trig"].tolist(),"gaussian_scores":o["gaussian"].tolist(),
            "signed_score_difference":gap.tolist(), "max_abs_score_difference":float(np.max(abs(gap))),
            "max_relative_score_difference_above_floor":float(np.max(abs(gap)/np.maximum(abs(o["trig"]),THRESHOLD))),
            "leading_quartic_gap":lead.tolist(),"tight_one_coordinate_integral_bound_pass": bounds,
            "signed_score_raw_vjp":vector_stats(o["grad_trig"](SIGNED),o["grad_gaussian"](SIGNED)),
        }
    residuals, edge_losses = {},{}
    for method in ("trig","gaussian"):
        residual = student[method]-teacher[method]
        clipped = np.clip(residual,-1,1)
        values = .5*clipped**2 + abs(residual)-abs(clipped)
        ref["weighted_losses"][method] = LAMBDA*math.fsum(values)/len(PAIRS)
        ref["weighted_gradients"][method] = student[f"grad_{method}"](LAMBDA*clipped/len(PAIRS))
        residuals[method],edge_losses[method] = residual,LAMBDA*values/len(PAIRS)
    r,g = ref["weighted_losses"]["trig"],ref["weighted_losses"]["gaussian"]
    gr = vector_stats(ref["weighted_gradients"]["trig"],ref["weighted_gradients"]["gaussian"])
    score_close = max(role["max_abs_score_difference"] for role in per_role.values()) <= .002
    grad_close = gr["relative_difference_l2"] is not None and gr["relative_difference_l2"] <= .05 and gr["cosine"] >= .995
    return {"per_role": per_role,
            "ordered_loss_terms": {"trig_residuals":residuals["trig"].tolist(),"gaussian_residuals":residuals["gaussian"].tolist(),
                                   "signed_residual_delta":(residuals["gaussian"]-residuals["trig"]).tolist(),
                                   "weighted_trig_huber_contributions":edge_losses["trig"].tolist(),
                                   "weighted_gaussian_huber_contributions":edge_losses["gaussian"].tolist(),
                                   "signed_weighted_huber_difference_by_edge":(edge_losses["gaussian"]-edge_losses["trig"]).tolist(),
                                   "trig_weighted_huber_dedup_without_reweight":float(np.mean(edge_losses["trig"][[0,1,3]])*len(PAIRS)),
                                   "gaussian_weighted_huber_dedup_without_reweight":float(np.mean(edge_losses["gaussian"][[0,1,3]])*len(PAIRS)),
                                   "reference_huber":r,"candidate_huber":g,"signed_difference":g-r,
                                   "signed_relative_difference":(g-r)/r if abs(r)>THRESHOLD else None},
            "weighted_full_raw_student_gradient":gr,
            "fit_closeness_gate":bool(score_close and grad_close),
            "dtype_checks":{str(dtype):check_precision(s,t,keys,ref,dtype) for dtype in (torch.float32,torch.float64)}}


def negatives():
    def k(delta):
        d = np.array(delta,dtype=float)
        return {"r1":float(np.prod(np.cos(d/2)**2)),"gaussian":float(np.exp(-.25*(d@d)))}
    chosen = [.25,-.3,.125,0.]
    shifted = [chosen[0]+2*math.pi,*chosen[1:]]
    a,b = k(chosen),k(shifted)
    assert math.isclose(a["r1"],b["r1"],abs_tol=1e-14) and abs(a["gaussian"]-b["gaussian"])>.9
    c,d = k((1.25,0,0,0)),k((1.25/math.sqrt(2),1.25/math.sqrt(2),0,0))
    assert math.isclose(c["gaussian"],d["gaussian"],abs_tol=1e-14) and abs(c["r1"]-d["r1"])>.001
    return {"periodicity":{"original_delta":chosen,"period_shifted_delta":shifted,"original":a,"shifted":b},
            "equal_distance_anisotropy":{"concentrated":c,"spread":d,"l2_distance":1.25}}


def parameter_composition(model, s, t, pairs):
    named = tuple(model.named_parameters())
    assert len(named) == 76 and model.transformer.wte.weight is model.lm_head.weight
    p = tuple(param for _,param in named)
    a = LAMBDA*native_loss(s,t,pairs,pairs)
    b = LAMBDA*comparator.relation_term(s,t,pairs,pairs)
    x = torch.autograd.grad(a,p,retain_graph=True)
    y = torch.autograd.grad(b,p)
    rows = {name: vector_stats(g,h) for (name,_),g,h in zip(named,x,y)}
    aa = math.sqrt(math.fsum(r["reference_l2"]**2 for r in rows.values()))
    bb = math.sqrt(math.fsum(r["candidate_l2"]**2 for r in rows.values()))
    err = math.sqrt(math.fsum(r["difference_l2"]**2 for r in rows.values()))
    dot = math.fsum(r["signed_dot"] for r in rows.values())
    return {"native_weighted_loss":a.item(), "gaussian_weighted_loss":b.item(),
            "parameters":sum(x.numel() for x in p), "tensors":len(named), "per_parameter_tensor":rows,
            "native_relation_parameter_gradient_l2":aa,"gaussian_relation_parameter_gradient_l2":bb,
            "relative_difference_l2":err/aa,"cosine":dot/(aa*bb)}


def endpoint(archive,teacher,reg,plan,seed):
    tape, manifest = plan
    batch = tape[0]
    saved, meta = load_slot(archive,"ordinary_kd",seed)
    model = make_student(saved["identity"],seed,reg,saved)
    before = model_digest(model)
    assert before == meta["final_model_tensor_sha256"] and saved["step"] == 127
    checks = []
    for window in batch:
        ids,attn,owned = collate((window,),model.config.eos_token_id,torch.device("cpu"))
        assert owned.tolist() == [[window.first_target-window.start <= i+1 < len(window.ids) for i in range(ids.shape[1]-1)]]
        assert attn.bool().tolist() == [[i<len(window.ids) for i in range(ids.shape[1])]]
        checks.append({"owned_targets":int(owned.sum()),"window_mask_and_ids_sha256":
                       digest({"input":ids.tolist(),"attention":attn.tolist(),"owned":owned.tolist()})})
    window = batch[0]
    ids,attn,_ = collate((window,),model.config.eos_token_id,torch.device("cpu"))
    with torch.no_grad():
        ht = _hidden(teacher,ids,attn)
    hs = _hidden(model,ids,attn)
    s_bank,t_bank,keys = _banks(hs,ht,window)
    raw_s,raw_t = (raw.detach()[0,[key.offset-window.start for key in keys]].clone() for raw in (hs,ht))
    p = torch.tensor(PAIRS,dtype=torch.long)
    parameter = parameter_composition(model,s_bank.values,t_bank.values,p) if seed == SEEDS[0] else None
    assert model_digest(model) == before
    return raw_s,raw_t,tuple(keys), {"weights":"saved ordinary-KD step-127 endpoint","seed":seed,
                                    "checkpoint":meta,"fit_schedule_sha256":manifest["schedule_sha256"],
                                    "fit_batch_windows":manifest["scheduled_windows"][0],"verified_fit_masks":checks,
                                    "parameter_composition":parameter}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","ledger","model","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    process = psutil.Process()
    process.cpu_affinity([2])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    print(f"ALT-LM-01 PID {process.pid}",flush=True)
    def retain(label,s,t,keys,source):
        record = {"fixture":label,"source":source,"pairs":PAIRS,"key_order":[vars(key) for key in keys],
                  "fit_feature_sha256":{"student":array_sha(s),"teacher":array_sha(t)},"metrics":fixture(s,t,keys)}
        np.savez(a.output / f"{label}.npz",student=s.numpy(),teacher=t.numpy())
        path = a.output / f"{label}.json"
        write(path,record)
        print(f"wrote {path}",flush=True)
    retain("initialization-104729",*frozen())
    reg,teacher,schedules,common = setup(a.archive,a.ledger,a.model)
    for seed in SEEDS:
        retain(f"ordinary_kd-step127-{seed}",*endpoint(a.archive,teacher,reg,schedules[seed],seed))
    write(a.output/"manifest.json",{"task":"ALT-LM-01","source_commit":git("rev-parse","HEAD").decode().strip(),
                                  "native_commit":NATIVE,"model_and_fit_source":common,"pid":process.pid,
                                  "started":started,"finished":datetime.now(timezone.utc).isoformat(),
                                  "wall_s":perf_counter()-begin,"affinity":process.cpu_affinity(),
                                  "torch":torch.__version__,"numpy":np.__version__,
                                  "negative_controls":negatives(),"training":0,"dev_or_holdout":0,"gpu":0,
                                  "hashes":{f.name:{"bytes":f.stat().st_size,"sha256":sha(f)} for f in sorted(a.output.iterdir())}})
    print("ALT-LM-01 complete",flush=True)


if __name__ == "__main__":
    main()
