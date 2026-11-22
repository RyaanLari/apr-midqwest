"""Check retained N1 replicates independently and summarize compiler/condition comparisons."""
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np


def check(directory):
    manifest=json.loads((directory/"manifest.json").read_bytes())
    for name,expected in manifest["output_sha256"].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Output bytes changed: {name}")
    aggregate={"replicate_blocks":0,"sampled_gradient_records_including_paired_corrections":0,
               "max_recomputed_relative_rms_abs_error":0.,"max_shift_vjp_vs_coordinate_fd":0.,
               "max_absolute_ideal_kernel_error_over_all_teachers_students":0.,"selected_line_cases":{}}
    for name,case in manifest["cases"].items():
        exact=json.loads((directory/(name+".json")).read_bytes())
        reference=np.asarray(exact["exact"]["ideal"]["local"]["raw_grad0"])
        refnorm=np.linalg.norm(reference)
        aggregate["max_absolute_ideal_kernel_error_over_all_teachers_students"]=max(
            aggregate["max_absolute_ideal_kernel_error_over_all_teachers_students"],
            exact["exact"]["ideal"]["local"]["max_abs_kernel_error_12"])
        for condition in exact["exact"].values():
            for mode in ("local","classical"):
                err=condition[mode]["fd_raw_coordinate00_abs_error"]
                if err is not None:
                    aggregate["max_shift_vjp_vs_coordinate_fd"]=max(aggregate["max_shift_vjp_vs_coordinate_fd"],err)
        with np.load(directory/(name+".npz"),allow_pickle=False) as samples:
            assert set(samples.files)==set(exact["simulated_shots"])
            for key in samples.files:
                measured=samples[key]
                assert measured.shape==(2,64,18) and np.isfinite(measured).all()
                for j,method in enumerate(("none","calibrated")):
                    delta=measured[j,:,2:]-reference.ravel()
                    actual=np.sqrt(np.mean(np.sum(delta*delta,axis=1)))/refnorm
                    expected=exact["simulated_shots"][key][method]["gradient"]["relative_rms_l2"]
                    aggregate["max_recomputed_relative_rms_abs_error"]=max(
                        aggregate["max_recomputed_relative_rms_abs_error"],abs(actual-expected))
                aggregate["replicate_blocks"]+=1
                aggregate["sampled_gradient_records_including_paired_corrections"]+=2*len(measured[0])
        if name.endswith(".line") or name=="EXT-YZ2-STAR-F-v1.complete":
            sc=exact["exact"]["stress"]["local"]
            raw=exact["simulated_shots"]["stress.local.2048"]["none"]
            corrected=exact["simulated_shots"]["stress.local.2048"]["calibrated"]
            bill=case["shots_per_setting"]["2048"]
            aggregate["selected_line_cases"][name]={
                "compiled":case["compilation"],"nil_noise_gradient_l2":refnorm,"total_settings":sum(case["settings"].values()),
                "cold_and_warm_shots_at_2048":[bill["cold_shots"],bill["warm_shots"]],
                "student_kernel_rmse_by_scenario":{k:v["local"]["rmse_student_six"] for k,v in exact["exact"].items()},
                "stress_largest_absolute_forward_error_over_12":sc["max_abs_kernel_error_12"],
                "stress_compiled_conservative_kernel_error_bound":sc["worst_case_unmitigated_kernel_error_bound"],
                "stress_classical_vs_local_student_discrepancy":exact["exact"]["stress"]["local_vs_classical_student_six_max_abs"],
                "stress_grad_l2_error_raw_and_true_assignment_inverse":[sc["grad0_l2_error"],sc["grad0_mitigated_l2_error"]],
                "stress_2048_l2_error_empirical_middle_95pct_calibrated":corrected["gradient"]["error_l2_empirical_025_975"],
                "stress_2048_relative_rms_raw_and_calibrated":[raw["gradient"]["relative_rms_l2"],corrected["gradient"]["relative_rms_l2"]]}
    assert aggregate["replicate_blocks"]==160 and aggregate["max_recomputed_relative_rms_abs_error"]<1e-10
    aggregate["single_event_95pct_hoeffding_halfwidth"]={str(q):math.sqrt(math.log(40)/(2*q)) for q in (256,2048)}
    aggregate["four_simultaneous_readout_error_rates_95pct_hoeffding_halfwidth"]=math.sqrt(math.log(160)/(2*16384))
    aggregate["max_stress_variance_scale_bound"]=(1-2*.04)**(-8)
    return aggregate


if __name__=="__main__":
    directory,out=map(Path,sys.argv[1:])
    with out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(check(directory),f,allow_nan=False,sort_keys=True,indent=2)
        f.write("\n")
