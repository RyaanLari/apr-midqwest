"""Execute the calibrated and locked CPU finite-shot experiment on named feature banks."""

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"src"))

from qrkd import dense, physical_sampling as shot
from qrkd.cli import git_info, read_json, sha256, write_json
from qrkd.feature_bank import TrajectoryBank
from qrkd.instrumentation_resources import peak_process_memory


CONFIG = ROOT/"configs/experiments/shot001_s1.json"
PROTOCOL = ROOT/"research/protocols/SHOT-001-S1.md"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def rng(seed, *scope):
    name = json.dumps([seed,*scope],separators=(",",":")).encode()
    value = int.from_bytes(hashlib.sha256(name).digest()[:16],"big")
    return np.random.default_rng(value), value


def features(raw, kind, wires):
    flat = np.asarray(raw,dtype=np.float64).reshape(len(raw),-1)
    width = flat.shape[1]
    count = 32 if kind == "wikitext" else width
    bins = flat.reshape(len(raw),count,-1).mean(-1)
    gain = math.sqrt(width/wires)/(width/count)
    return flat, bins.reshape(len(raw),-1,wires).sum(1), gain


def parity(s,t,ordered_pair,tape,kind,ref,tolerances):
    pairs = torch.from_numpy(ordered_pair.copy())
    spec = dense.KernelSpec(tape.wires,tape.repetitions,tape.method)

    def prepare(x):
        result = torch.tensor(x,dtype=torch.float64).requires_grad_()
        bins = result.reshape(len(x),32,-1).mean(-1) if kind == "wikitext" else result
        return result, bins

    raw, svec = prepare(s)
    _teacher, tvec = prepare(t)
    ys = dense.pair_values(svec,pairs,spec).values
    yt = dense.pair_values(tvec.detach(),pairs,spec).values
    loss = torch.nn.functional.smooth_l1_loss(ys,yt,reduction="mean",beta=1)
    gradient, = torch.autograd.grad(loss,raw)
    isolated, ivec = prepare(s[ordered_pair].reshape(2*len(pairs),-1))
    independent_pairs = torch.arange(2*len(pairs)).reshape(-1,2)
    pair_value = dense.pair_values(ivec,independent_pairs,spec).values
    pair_grad, = torch.autograd.grad(pair_value.sum(),isolated)

    def native(derivative):
        width = s.shape[1]
        divisor = width/32 if kind == "wikitext" else 1
        axes = np.arange(width)//int(divisor) % tape.wires
        return derivative[...,axes]/divisor

    values = max(np.max(np.abs(ref["student"][0]-ys.detach().numpy())),
                 np.max(np.abs(ref["teacher"][0]-yt.detach().numpy())))
    errors = {"value_abs":float(values),
              "batch_gradient_abs":float(np.max(np.abs(native(ref["gradient"][0])-gradient.numpy()))),
              "pair_gradient_abs":float(np.max(np.abs(native(ref["pair_gradient"][0])-pair_grad.numpy().reshape(len(pairs),2,-1)))),
              "loss_abs":abs(float(loss.detach())-float(ref["loss"][0]))}
    if (max(errors["value_abs"],errors["loss_abs"]) > tolerances["value"] or
            max(errors["pair_gradient_abs"],errors["batch_gradient_abs"]) > tolerances["raw_gradient"]):
        raise ValueError(f"Independent ideal-measurement parity failed: {errors}.")
    return errors


def controls():
    pairs = np.array([[0,1]])
    results = {}
    for distance in (1e-8,.27,math.pi/2,math.pi-1e-8):
        for r in (1,2):
            angles = np.array([[distance],[0.]])
            tape = shot.make_tape(angles,angles,pairs,"fidelity",r)
            record = shot.exact(tape)
            p, grad = float(record["student"][0,0]), float(record["pair_gradient"][0,0,0,0])
            np.testing.assert_allclose((p,grad),(math.cos(r*distance/2)**2,-r/2*math.sin(r*distance)),
                                       rtol=0,atol=2e-15)
            results[f"one_wire_delta={distance:.9g}_r{r}"] = {"exact_probability":p,"first_angle_gradient":grad}
    invalid_shift = (math.cos(.27+math.pi/2)**2-math.cos(.27-math.pi/2)**2)/2
    assert abs(invalid_shift) < 1e-15
    assert abs(results["one_wire_delta=0.27_r2"]["first_angle_gradient"]) > .5
    results["simultaneous_all_occurrences_shift"] = invalid_shift
    mixed_angle = np.array([[math.pi/2,0.],[0.,0.]])
    repeated = np.array([[0,0],[0,1],[1,0],[0,1]])
    mixed = shot.make_tape(mixed_angle,mixed_angle,repeated,"first_wire_hs",1)
    plug = shot.exact(mixed)
    np.testing.assert_allclose(plug["student"],.5,atol=1e-15)
    np.testing.assert_allclose(plug["pair_gradient"][0,1],plug["pair_gradient"][0,2,::-1],atol=1e-15)
    results["mixed_first_wire"] = {"purity":float(plug["student"][0,0]),
                                   "pair_multiplicities":np.bincount(mixed.pair_inverse).tolist(),
                                   "plug_in_settings":mixed.settings("plug_in"),
                                   "independent_settings":mixed.settings("independent")}
    p,t = .8,.21
    loss_p,loss_u = 0.,0.
    for a,b,c,d in product((0,1),repeat=4):
        mass = p**(a+b)*(1-p)**(2-a-b)*t**(c+d)*(1-t)**(2-c-d)
        loss_p += mass*.5*((a+b-c-d)/2)**2
        loss_u += mass*.5*(a-c)*(b-d)
    true = .5*(p-t)**2
    expected = (p*(1-p)+t*(1-t))/4
    np.testing.assert_allclose((loss_p-true,loss_u-true),(expected,0),rtol=0,atol=1e-15)
    results["two_shot_huber"] = {"true":true,"plugin_mean":loss_p,"independent_mean":loss_u,
                                "expected_plugin_bias":expected}
    pauli_angles = np.array([[.6,-.7],[1.2,.5],[-.24,2.01]])
    t = shot.make_tape(pauli_angles,pauli_angles,np.array([[0,1],[0,2]]),"first_wire_hs",1)
    g, seed = rng(949171,"paired_covariance")
    q, count = 8, 131072
    measured = shot.means(g,t.student,q,count,signed=True)
    pair_values = .5+.5*np.einsum("rc,rpc->rp",measured[:,0],measured[:,1:])
    estimates = (pair_values[:,0]-pair_values[:,0].mean())*(pair_values[:,1]-pair_values[:,1].mean())
    cov_expected = np.sum((1-t.student[0]**2)*t.student[1]*t.student[2])/(4*q)
    empirical = float(estimates.mean())
    se = float(estimates.std(ddof=1)/math.sqrt(count))
    if abs(empirical-cov_expected) > 5*se or abs(empirical) <= 5*se:
        raise AssertionError("Shared-row covariance or independent-pair negative control failed.")
    results["paired_covariance"] = {"shots_per_axis":q,"replicas":count,"seed":seed,"expected":float(cov_expected),
                                    "estimated":empirical,"estimated_standard_error":se,
                                    "independent_pair_control":0,"modeled_shots":q*count*3*len(t.student)}
    return results


def direction(exact,estimated,norm_floor):
    axes = tuple(range(estimated.ndim-2,estimated.ndim))
    nominal = np.sqrt(np.sum(exact**2,axis=axes))
    gnorm = np.sqrt(np.sum(estimated**2,axis=axes))
    error = np.sqrt(np.sum((estimated-exact)**2,axis=axes))
    live = np.broadcast_to(nominal>norm_floor,gnorm.shape)
    has_direction = live & (gnorm>norm_floor)
    dot = np.sum(estimated*exact,axis=axes)
    cos = np.divide(dot,gnorm*nominal,out=np.full_like(gnorm,-1),where=has_direction)
    return error,nominal,cos,live,has_direction


def metrics(result,ref,scale,criteria):
    floor = criteria["norm_floor"]
    ds,dt = (result[key]-ref[key] for key in ("student","teacher"))
    pair_error,pair_norm,pair_cos,pair_live,pair_defined = direction(
        scale*ref["pair_gradient"],scale*result["pair_gradient"],floor)
    error,signal,cos,valid,directional = direction(scale*ref["gradient"],scale*result["gradient"],floor)
    norm = float(signal[0])
    rms = float(np.sqrt(np.mean(error**2)))
    loss = result["loss"]-ref["loss"]
    loss_se = float(loss.std(ddof=1)/math.sqrt(len(loss)))
    rel = np.divide(pair_error,pair_norm,out=np.zeros_like(pair_error),where=pair_live)
    p95_rel = float(np.quantile(rel[pair_live],.95)) if pair_live.any() else None
    p05_pair_cos = float(np.quantile(pair_cos[pair_live],.05)) if pair_live.any() else None
    record = {
        "student_RMSE":float(np.sqrt(np.mean(ds**2))),"teacher_RMSE":float(np.sqrt(np.mean(dt**2))),
        "student_p95_abs":float(np.quantile(np.abs(ds),.95)),"teacher_p95_abs":float(np.quantile(np.abs(dt),.95)),
        "student_signed_bias":float(ds.mean()),"teacher_signed_bias":float(dt.mean()),
        "true_loss":float(ref["loss"][0]),"loss_signed_bias":float(loss.mean()),
        "loss_bias_se":loss_se,"loss_bias_95pct_halfwidth":1.96*loss_se,
        "negative_estimated_losses":int(np.count_nonzero(result["loss"]<0)),
        "pair_p95_relative_gradient":p95_rel,"pair_p05_cosine":p05_pair_cos,
        "pair_nominally_stationary":int(np.count_nonzero(pair_norm<=floor)),
        "pair_missing_live_directions":int(np.count_nonzero(pair_live & ~pair_defined)),
        "batch_raw_gradient_norm":norm,"batch_raw_gradient_RMS_absolute_error":rms,
        "batch_gradient_relative_RMS":rms/norm if norm>floor else None,
        "batch_gradient_snr":norm/rms if rms>0 else None,
        "batch_gradient_mean_bias_norm":float(scale*np.linalg.norm((result["gradient"]-ref["gradient"]).mean(0))),
        "batch_gradient_p05_cosine":float(np.quantile(cos[valid],.05)) if valid.any() else None,
        "batch_missing_live_directions":int(np.count_nonzero(valid & ~directional)),
        "replicas":len(loss),
    }
    limit = criteria["p05_direction_cosine"]
    record["passes"] = bool(
        max(record["student_p95_abs"],record["teacher_p95_abs"])<=criteria["p95_abs_value"] and
        p95_rel is not None and p95_rel<=criteria["p95_pair_grad_relative"] and p05_pair_cos>=limit and
        record["batch_gradient_relative_RMS"] is not None and
        record["batch_gradient_relative_RMS"]<=criteria["batch_relative_rms"] and record["batch_gradient_p05_cosine"]>=limit)
    replicate_data = np.stack((ds.mean(1),dt.mean(1),loss,error,cos,valid),axis=-1)
    return record,replicate_data


def cold(tape,ref,scale,conf,phase,content,out):
    cfg = conf["selection"]
    stage = cfg if phase=="calibration" else conf["audit"]
    all_rows, samples = [],{}
    for q in cfg["budgets"]:
        for model in ("physical","gaussian") if phase=="audit" and stage["paired_gaussian"] else ("physical",):
            rs, seed = rng(stage["seed"],content["cell"],q,model)
            by_estimator = shot.sample(tape,rs,q,stage["replicas"],gaussian=model=="gaussian")
            rep_count = stage["replicas"]
            for estimator in ("plug_in","independent"):
                data, replicates = metrics(by_estimator[estimator],ref,scale,cfg)
                settings = tape.settings(estimator)
                samples[f"{model}_{estimator}_{q}"] = replicates
                all_rows.append({"shots":q,"model":model,"estimator":estimator,"seed":seed,
                                 "settings":settings,"cold_shots":q*(settings["student"]+settings["teacher"]),
                                 "warm_shots":q*settings["student"],"ten_update_shots":q*(10*settings["student"]+settings["teacher"]),
                                 "replicates_count":rep_count,"plugin_clipped_fraction":by_estimator["plugin_clipped_fraction"],**data})
    stem = out/f"{phase}-{content['cell']}"
    np.savez_compressed(stem.with_suffix(".npz"),**samples)
    write_json(stem.with_suffix(".json"),{**content,"phase":phase,"results":all_rows})
    return all_rows


def warm(tape,ref,scale,config,cell):
    q,n,episodes = [config[k] for k in ("q","updates_per_target","outer_target_episodes")]
    details = {}
    for shared in (False,True):
        errors = []
        for k in range(episodes):
            rs, _ = rng(config["seed"],cell,shared,k)
            records = shot.sample(tape,rs,q,n,shared_teacher=shared)["independent"]["gradient"]
            errors.append(float(scale*np.linalg.norm(records.mean(0)-ref["gradient"][0])))
        mode = "warm_cached" if shared else "cold_remeasured"
        settings = tape.settings("independent")
        details[mode] = {
            "absolute_RMS":float(np.sqrt(np.mean(np.square(errors)))),"per_episode_errors":errors,"shots_per_setting":q,
            "gradient_raw_norm":float(scale*np.linalg.norm(ref["gradient"][0])),
            "updates_per_episode":n,"episodes":episodes,
            "simulated_shots":episodes*q*(n*settings["student"]+(1 if shared else n)*settings["teacher"])}
    return details


def get_cell(cell,kind,cohort,step,mode,spec,cfg):
    indices, ordered_pairs = np.unique(cell.pairs[:cfg["pairs_per_cell"]],return_inverse=True)
    pairs = ordered_pairs.reshape(-1,2)
    n = cfg["n_qubits"]
    s,sangle,scale = features(cell.student[indices],kind,n)
    t,tangle,_  = features(cell.teacher[indices],kind,n)
    tape = shot.make_tape(sangle,tangle,pairs,spec["measurement"],spec["repetitions"])
    ref = shot.exact(tape)
    error = parity(s,t,pairs,tape,kind,ref,cfg["exact_tolerances"])
    content = {"cell":f"{kind}-{cohort}-{step:03d}-{mode}","domain":kind,"cohort":cohort,"step":step,
               "mode":mode,"ordered_endpoints":[[cell.keys[i],cell.keys[j]] for i,j in cell.pairs[:len(pairs)]],
               "unique_indices":indices.tolist(),"compact_pair_positions":pairs.tolist(),"native_widths":[s.shape[1],t.shape[1]],
               "raw_student_gradient_scale":scale,"exact_parity":error,
               "exact_student_pair_range":[float(ref["student"].min()),float(ref["student"].max())],
               "exact_teacher_pair_range":[float(ref["teacher"].min()),float(ref["teacher"].max())]}
    return tape,ref,scale,content


def decision(cfg,initial):
    result = {}
    for domain in initial:
        result[domain] = {}
        for mode,spec in cfg["methods"].items():
            if not spec["selection"]:
                continue
            counts = cfg["selection"]["budgets"]
            good = []
            for q in counts:
                rows = [r for r in initial[domain][mode] if r["shots"]==q and r["estimator"]=="independent"]
                if len(rows) != 2:
                    raise ValueError("Selection requires exactly two development checkpoints.")
                if all(row["passes"] for row in rows):
                    good.append(q)
            result[domain][mode] = {"selected_q":min(good) if good else None,"qualifying_q":good,
                                    "largest_diagnostic_q":max(counts),"estimator":"independent","all_modeled_not_physical":True}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--canonical",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--logical-cpu",type=int)
    args = cli.parse_args()
    out= args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cfg = read_json(CONFIG)
    core = cfg["runtime"]["logical_cpu_default"] if args.logical_cpu is None else args.logical_cpu
    psutil.Process().cpu_affinity([core])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start,wall,cpu = utc(),time.perf_counter(),time.process_time()
    print(f"pid={os.getpid()} SHOT-001 output={out}",flush=True)
    code = git_info(ROOT)
    completed,fail,shot_count = [],None,0
    try:
        checks = controls()
        shot_count = checks["paired_covariance"]["modeled_shots"]
        write_json(out/"controls.json",checks)
        bank_record = read_json(ROOT/cfg["bank_receipt"])
        banks = {domain:TrajectoryBank(args.canonical/capture["canonical_relative"],
                                       expected_manifest_sha256=capture["manifest_sha256"])
                 for domain,capture in zip(("mnist","wikitext"),bank_record["captures"],strict=True)}
        initial = {domain:{mode:[] for mode in cfg["methods"]} for domain in banks}
        warm_records = {}
        for phase in ("calibration","audit"):
            for domain,bank in banks.items():
                cells = [("validation",step) for step in bank.steps[:2]]
                if phase=="audit":
                    cells.append(("late",bank.steps[-1]))
                for cohort,step in cells:
                    data = bank.load(cohort,step,purpose="validate" if cohort=="validation" else "late_score")
                    for mode,spec in cfg["methods"].items():
                        if time.perf_counter()-wall >= 60*cfg["runtime"]["wall_cap_minutes"]:
                            raise TimeoutError("Reached the frozen SHOT-001 wall cap.")
                        tape,ref,scale,content = get_cell(data,domain,cohort,step,mode,spec,cfg)
                        key = content["cell"]
                        rows = cold(tape,ref,scale,cfg,phase,content,out)
                        shot_count += sum(r["cold_shots"]*r["replicates_count"] for r in rows
                                          if r["estimator"]=="independent" and r["model"]=="physical")
                        completed.append((phase,key))
                        if phase=="calibration":
                            initial[domain][mode].extend(rows)
                        elif cohort=="validation" and step==bank.steps[1]:
                            warm_records[key]=warm(tape,ref,scale,cfg["warm"],key)
                            shot_count += sum(v["simulated_shots"] for v in warm_records[key].values())
                    print(f"{phase} {domain} {cohort} step={step}",flush=True)
            if phase=="calibration":
                write_json(out/"selection.json",decision(cfg,initial))
                write_json(out/"selection-seal.json",{"filename":"selection.json","sha256":sha256(out/"selection.json"),"sealed_at":utc()})
        if sha256(out/"selection.json") != read_json(out/"selection-seal.json")["sha256"]:
            raise ValueError("Calibration decision changed after independent audit.")
        write_json(out/"warm.json",warm_records)
    except (Exception,KeyboardInterrupt) as error:
        fail = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    write_json(out/"manifest.json",{"task_id":"SHOT-001","id":"S1","code":code,
               "config_sha256":sha256(CONFIG),"protocol_sha256":sha256(PROTOCOL),
               "pid":os.getpid(),"started_at":start,"finished_at":utc(),"exit_code":int(fail is not None),"error":fail,
               "cpu_affinity":psutil.Process().cpu_affinity(),"torch":str(torch.__version__),"numpy":np.__version__,
               "wall_seconds":time.perf_counter()-wall,"cpu_seconds":time.process_time()-cpu,
               "peak_cpu_resident":peak_process_memory(),"modeled_physical_route_shots_in_study":shot_count,
               "physical_shots":0,"argv":[sys.executable,"-s","-B","-X","utf8",*sys.argv],"completed_cells":completed,
               "replicate_npz_columns":["mean_student_error","mean_teacher_error","signed_loss_error",
                                        "raw_batch_gradient_absolute_error","batch_gradient_cosine","batch_gradient_defined"],
               "files_sha256":{p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}})
    return int(fail is not None)


if __name__=="__main__":
    raise SystemExit(main())
