"""Compare the pinned producer return to the previously frozen independent oracle."""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import tempfile
import math

from check import ASSETS, KEEP, blob, byte_data, fit_inputs, need, np, sha, torch
from dense_oracle import ALL_EDGES, NATIVE_EDGES, SIGNED, gate

SOURCE=("68b570e00a33cd067509e91dff5154af7ec61d9c",
        "workstreams/classical_baselines/language_local_observable/observable.py",
        "576efcb37dbb0546fce84b70101082335969f6243b8b917b2a82ce62ac212b48")
RESULT_SHA="f05f683a0a4d0b0022eaf5c80521805fbc0cdf958a1345e65356b75e528f2cb7"
ORACLE_SHA="3c79a93220ce30bf185a0bb9c95a907675a9e62ea6606aba22214b3d8846ef5f"


def load_public(path):
    spec=importlib.util.spec_from_file_location("producer_hs1_closed_box",path)
    actor=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor)
    return actor


def maxerr(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def all_coordinates(actor,oracle_npz,sealed):
    report=[]
    pairs=torch.tensor(NATIVE_EDGES,dtype=torch.long)
    full=torch.tensor(ALL_EDGES,dtype=torch.long)
    fit,_=fit_inputs()
    for (index,raw,_out,_old),historical in zip(fit,sealed,strict=True):
        for dtype,score_tol,adjoint_tol in (("float64",1e-11,1e-11),("float32",3e-6,3e-7)):
            dt=getattr(torch,dtype)
            s,t=[torch.from_numpy(raw[k]).to(dt).detach().clone().requires_grad_(True) for k in ("student","teacher")]
            val,left,right=actor.loss_with_scores(s,t,pairs)
            w=torch.tensor(SIGNED,dtype=dt)
            grad,tgrad=torch.autograd.grad(val,(s,t),retain_graph=True,allow_unused=True)
            (signed,)=torch.autograd.grad((left*w).sum(),s)
            need(tgrad is None and not right.requires_grad,"Producer teacher target gradient must remain detached.")
            returned=historical["weighted_huber_fp"+dtype.removeprefix("float")]
            need(historical["batch_index"]==index and returned["weighted_raw_vjp_sha256"]==sha(byte_data(grad.detach().numpy()))
                 and returned["signed_raw_vjp_sha256"]==sha(byte_data(signed.detach().numpy()))
                 and returned["weighted_huber"]==float(val.detach()) and returned["student_ordered_scores"]==left.detach().tolist()
                 and returned["teacher_ordered_scores"]==right.detach().tolist(),"Stored vectors/gradients differ from the exact replay.")
            errs={}
            values={"weighted_student_derivative":grad,"signed_student_vjp":signed,
                    "student_training_scores":left,"teacher_training_scores":right,
                    "teacher_all__hs1":actor.exact_scores(t.detach(),full),
                    "teacher_all__uncoupled_hs1":actor.exact_scores(t.detach(),full,entangled=False)}
            for name,x in values.items():
                arr=x.detach().numpy()
                ref=oracle_npz[f"{index:03d}__{dtype}__{name}"]
                err=maxerr(arr,ref)
                allowed=adjoint_tol if name in ("weighted_student_derivative","signed_student_vjp") else score_tol
                need(arr.shape==ref.shape and np.isfinite(arr).all() and err<=allowed,
                     "Producer differs from explicit dense raw oracle.")
                errs[name]=err
            report.append({"batch_index":index,"dtype":dtype,"maximum_absolute_errors":errs,
                           "weighted_student_derivative_l2":float(grad.norm()),"teacher_gradient_absent":True,
                           "weighted_student_coordinates":grad.numel(),"signed_student_coordinates":signed.numel()})
    return report


def benchmark_records(measurements):
    reproduced={}
    known=(("first_real_window",[10],4),("six_real_windows",list(KEEP),24))
    for scene,windows,count in known:
        table=measurements[scene]
        need(table["window_ids"]==windows and table["ordered_pairs_per_role"]==count
             and table["warmups"]==30 and table["timed_repetitions"]==101 and table["paired_teacher_plus_student"],
             "Timing setup differs from the fixed workload or warmup doses.")
        raw={}
        stats={}
        for method in ("closed_xz","dense_partial_trace"):
            timings=table["raw"][method]
            claimed=table["stats"][method]
            phases={}
            for phase,entry in (("forward","forward_ns"),("backward","backward_ns")):
                values=timings[entry]
                need(len(values)==101 and all(type(v) is int and v>0 for v in values),
                     "A timing iteration is missing or invalid.")
                measured=np.percentile(values,[10,50,90]).tolist()
                item=claimed[entry]
                need(all(x==item[k] for x,k in zip(measured,("p10_ns","median_ns","p90_ns"),strict=True))
                     and item["median_ns_per_ordered_pair"]==measured[1]/count,
                     "Reported timing percentiles or ordered-occurrence normalization differ.")
                phases[phase]={"p10_ns":measured[0],"median_ns":measured[1],"p90_ns":measured[2],
                               "median_ns_per_pair_per_role_count":measured[1]/count}
            raw[method]=[x+y for x,y in zip(timings["forward_ns"],timings["backward_ns"],strict=True)]
            stored=claimed["backward_saved_storage"]
            need(stored["retained_loss_graph"] and all(type(v) is int and v>0 for k,v in stored.items()
                 if k!="retained_loss_graph"),"Autograd saved-storage receipt is invalid.")
            stats[method]={"phase_timing":phases,"median_combined_ns":statistics.median(raw[method]),
                           "backward_saved_storage":stored}
        ratio=[a/b for a,b in zip(raw["dense_partial_trace"],raw["closed_xz"],strict=True)]
        reproduced[scene]={"ordered_pair_occurrences_per_role":count,"methods":stats,
                           "median_paired_dense_over_closed":statistics.median(ratio),
                           "median_paired_dense_over_closed_closed_runs_first":statistics.median(ratio[::2]),
                           "median_paired_dense_over_closed_dense_runs_first":statistics.median(ratio[1::2])}
    return reproduced


def agreement(independent,producer):
    expected=gate(independent["windows"])
    received=producer["decision"]
    need(expected["advance"]==received["eligible"]
         and expected["strict_windows_won"]==received["strict_hs1_wins_vs_global"]
         and expected["live_weighted_raw_student_adjoint_all_six"]==received["checks"]["all_finite_nonzero_student_raw_gradients"]
         and expected["meets_no_cnot_mean"]==received["checks"]["mean_at_least_no_cnot"],
         "A registered gate decision differs.")
    routes=(("hs1","hs1_spearman","mean_hs1"),("fidelity","retained_global_row_l2_spearman","mean_global_row_l2"),
            ("uncoupled_hs1","no_cnot_hs1_spearman","mean_no_cnot_hs1"))
    for key,per_row,mean in routes:
        need(math.isclose(expected["mean"][key],received[mean],rel_tol=0,abs_tol=1e-12),"Mean rank differs.")
        for i,p in zip(independent["windows"],producer["rows"],strict=True):
            need(i["batch_index"]==p["batch_index"] and i["fit_keys"]==p["identity"]["keys"]
                 and math.isclose(i["rho"][key],p[per_row],rel_tol=0,abs_tol=1e-12),
                 "A per-window fit mask, rank or distance is misbound.")
    for i,p in zip(independent["windows"],producer["rows"],strict=True):
        need(maxerr(1-np.array(i["teacher_offdiag"]["hs1"]),p["hs1_offdiag_kernel"])<=1e-11 and
             maxerr(i["teacher_diag_hs1"],p["hs1_unnormalized_teacher_diagonal"])<=1e-11 and
             maxerr(1-np.array(i["teacher_offdiag"]["uncoupled_hs1"]),p["no_cnot_offdiag_kernel"])<=1e-11,
             "Stored teacher scores or unnormalized purity differ.")
    return expected



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("producer","oracle","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--cpu",type=int)
    args=parser.parse_args()
    import psutil
    proc=psutil.Process()
    if args.cpu is not None:
        need(args.cpu in proc.cpu_affinity(),"Selected CPU was unavailable.")
        proc.cpu_affinity([args.cpu])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    raw=args.producer.read_bytes()
    need(sha(raw)==RESULT_SHA,"Unexpected raw producer result.")
    pred=json.loads(raw)
    raw=(args.oracle/"result.json").read_bytes()
    need(sha(raw)==ORACLE_SHA,"The previously frozen oracle receipt differs.")
    reference=json.loads(raw)
    oracle=args.oracle/"dense-feature-oracle.npz"
    need(sha(oracle.read_bytes())==reference["oracle_numeric_archive_sha256"],"Oracle data bytes differ.")
    with tempfile.TemporaryDirectory() as d:
        alt=Path(d)/"observable.py"
        alt.write_bytes(blob(SOURCE))
        with np.load(oracle,allow_pickle=False) as oracle_data:
            numeric=all_coordinates(load_public(alt),oracle_data,pred["rows"])
    timings=benchmark_records(pred["benchmark"])
    need(pred["torch_threads"]==1 and len(pred["cpu_affinity"])==1 and not pred["cuda_initialized"]
         and pred["model_loads"]==pred["new_scores"]==pred["model_updates"]==pred["teacher_logits_opened"]==0
         and not torch.cuda.is_initialized(),"CPU-only timing or data custody differs.")
    result={"producer_result_sha256":RESULT_SHA,"dense_oracle_result_sha256":ORACLE_SHA,
            "coordinate_agreement":numeric,"producer_timing_reaggregated":timings,
            "independent_gate":agreement(reference,pred),"producer_gate":pred["decision"],
            "producer_recorded_cpu":pred["cpu_affinity"],"producer_torch":pred["torch"],
            "producer_peak_working_set_bytes":pred["process_peak_working_set_bytes"],
            "local_cpu":proc.cpu_affinity(),"local_torch":torch.__version__,
            "local_score_or_model_load":0}
    with args.output.open("x",encoding="utf8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":"complete","sha256":sha(args.output.read_bytes())}))


if __name__=="__main__":
    main()
