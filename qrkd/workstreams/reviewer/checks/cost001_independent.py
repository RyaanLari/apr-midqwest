"""Independent reconstruction of COST-001 counts, actual CPU step and conditional shift VJP."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np

CODE="bdf8e344985f74023c4e69322b9a932cf736625c"


def git(path):
    return subprocess.check_output(["git","show",CODE+":"+path])


def reconstruct_gradient(cfg):
    # R2 state = E (R0 ⊗ R1) E (R0 ⊗ R1) |00>. Product rule gives
    # both contributions of each shared angle without shifting any circuit.
    E=np.eye(4)[[0,1,3,2]]
    initial=np.array([1.,0,0,0])
    def branch(x):
        angles=np.asarray(x).reshape(-1,2).sum(0)
        rs=[]; deriv=[]
        for a in angles:
            c,s=math.cos(a/2),math.sin(a/2)
            rs.append(np.array([[c,-s],[s,c]]))
            deriv.append(np.array([[-s,-c],[c,-s]])/2)
        U=E@np.kron(*rs)
        out=[]
        for w in range(2):
            gates=rs.copy()
            gates[w]=deriv[w]
            D=E@np.kron(*gates)
            out.append((D@U+U@D)@initial)
        return U@U@initial,out
    student=[branch(x) for x in cfg["student"]]
    teacher=[branch(x)[0] for x in cfg["teacher"]]
    pairs=cfg["ordered_pairs"]
    grad=np.zeros(np.asarray(cfg["student"]).shape)
    for a,b in pairs:
        p,dp=student[a]; q,dq=student[b]
        v=p@q
        delta=v*v-(teacher[a]@teacher[b])**2
        cot=max(-1.,min(1.,delta))/len(pairs)
        for w in (0,1):
            grad[a,w::2]+=cot*2*v*(q@dp[w])
            grad[b,w::2]+=cot*2*v*(p@dq[w])
    return grad


def device(ledger,first,cfg):
    settings=ledger["conditional_device_work"]["schedules"]
    unique={tuple(sorted((i,j))) for i,j in first["draw"]["quantum"] if i!=j}
    ordered=[(i,j) for i,j in first["draw"]["quantum"] if i!=j]
    d1_pairs=list(combinations(range(24),2))
    result={}
    scenario_count=0
    for name,(entries,project,channels) in {
        "TRAIN-S02-symmetric":(unique,False,1),"TRAIN-S02-occurrence":(ordered,False,1),
        "D1-YZ2-fidelity":(d1_pairs,False,2),"D1-YZ2-projected":(d1_pairs,True,2)}.items():
        endpoints={e for pair in entries for e in pair}
        # Enumerate experiments requiring separate samples using explicit labels.
        if project:
            base=[(row,b) for row in endpoints for b in ("X","Y","Z")]
            shifted=[(row,b,w,c,r,s) for row,b in base for w in range(4)
                     for c in range(channels) for r in range(2) for s in (-1,1)]
            baseline=len(base)*2
            native_cx=2*3
        else:
            base=list(entries)
            shifted=[(pair,slot,w,c,r,s) for pair in base for slot in (0,1)
                     for w in range(4) for c in range(channels) for r in range(2) for s in (-1,1)]
            baseline=len(base)
            native_cx=2*3
        stu,tea=baseline+len(shifted),len(base)
        rotations=(1 if project else 2)*4*channels*2
        result[name]={"student_settings":stu,"teacher_settings":tea,"cold_64_shots":64*(stu+tea)}
        for q in (64,256,1024,4096):
            data=settings[name]["shot_grid"][str(q)]
            assert data["counts"]["student"]["settings"]==stu
            assert data["counts"]["cold_teacher"]["settings"]==tea
            for scenario in cfg["cost_scenarios"]:
                z=data["scenarios"][scenario["name"]]
                steps=scenario["students"]*scenario["steps_each"]
                for side,nsettings in (("student",steps*stu),("teacher",scenario["teacher_builds"]*tea),
                                       ("total",steps*stu+scenario["teacher_builds"]*tea)):
                    shots=nsettings*q
                    expected={"settings":nsettings,"shots":shots,"register_initializations":shots,
                              "branches_or_inverse_branches":shots*(1 if project else 2),
                              "logical_ry_or_rz_instances":shots*rotations,"logical_cnot_instances":shots*native_cx,
                              "logical_measurement_basis_gate_instances":shots*(4 if project else 0),
                              "bound_angle_payload_bytes_fp64":8*nsettings*rotations,
                              "packed_return_bitstring_payload_bytes":shots}
                    assert z[side]==expected
                assert all(z["amortized_per_student_step"][k]==v/steps for k,v in z["total"].items())
                assert z["actual_qpu_shots"]==0 if "actual_qpu_shots" in z else z["physical_execution_seconds"] is None
                assert z["compile_queue_transfer_and_control_seconds"] is None
                assert all(math.isclose(t["seconds"],z["total"]["shots"]*t["microseconds_per_shot"]/1e6)
                           for t in z["hypothetical_serial_shot_only_seconds"])
                scenario_count+=1
    return {"schedules":result,"checked_scenario_rows":scenario_count}


def cpu(ledger,root,cfg):
    archive=ledger["archived_measured_resources"]
    n_steps={}
    first=None
    for tag in ("cpu_primary","cuda","cpu_replay"):
        record=archive[tag]; folder=root/record["run_id"]
        for name,receipt in record["files"].items():
            raw=(folder/name).read_bytes()
            assert len(raw)==receipt["bytes"] and hashlib.sha256(raw).hexdigest()==receipt["sha256"]
        rows=[json.loads(x) for x in (folder/"train.jsonl").read_bytes().splitlines()]
        if tag=="cpu_primary":
            first=rows[0]
        elapsed=json.loads((folder/"manifest.json").read_bytes())["details"]["train_elapsed_seconds_including_checkpoints"]
        assert abs(elapsed-sum(x["wall_seconds"] for x in rows)-record["elapsed_minus_step_sum"])<1e-12
        n_steps[tag]=len(rows)
        for row,entry in zip(rows,record["steps"],strict=True):
            pairs=row["draw"]["quantum"]; nrow=len({i for ij in pairs for i in ij})
            assert entry["ids"]==row["batch_ids"] if "batch_ids" in row else entry["ids"]==row["ids"]
            assert entry["rkd_distance_tuple_occurrences"]==len(row["draw"]["distance"])
            assert entry["rkd_angle_tuple_occurrences"]==len(row["draw"]["angle"])
            for side in ("teacher","student"):
                meta=row["relation_metadata"][side]
                w=meta["feature_width"]; n=meta["n_qubits"]; depth=meta["repetitions"]
                assert meta["logical_grouped_ry_gates"]==nrow*n*depth and meta["logical_cnot_gates"]==nrow*(n-1)*depth
                assert meta["one_final_state_batch_bytes"]==nrow*2**n*4 and meta["angle_sum_additions"]==nrow*(w-n)
    p=ledger["cpu_instrumented_profile"]; routes=p["cpu_step_measurements"]
    event_counts={}
    warm=routes["dense_warm"]
    for name,row in [("uncached",routes["dense_uncached"]),("cold",routes["dense_cold"]),
                     ("mps",routes["mps_uncached"])]+[("warm"+str(i),r) for i,r in enumerate(warm)]:
        stages=Counter(e["stage"] for e in row["events"])
        assert all(stages[s]==1 for s in ("student_backward","student_model_forward","student_kernel_forward","optimizer_update"))
        assert stages["teacher_model_forward"]==stages["teacher_kernel_forward"]==int(not name.startswith("warm"))
        assert row["draw"]==first["draw"] and row["loss_and_update_check"]["objective"]==first["loss"]
        if name!="mps":
            assert row["student_post_update_sha256"]==routes["dense_uncached"]["student_post_update_sha256"]
        assert row["sync"]["actual_accelerator_synchronizations"]==0
        event_counts[name]=[stages["teacher_model_forward"],stages["student_model_forward"],stages["student_backward"],stages["optimizer_update"]]
    cold=routes["dense_cold"]["wall_seconds_instrumented_step"]
    warm_median=statistics.median(r["wall_seconds_instrumented_step"] for r in warm)
    host=ledger["cpu_same_batch_amortization"]
    assert host["cold_observation_seconds"]==cold and host["warm_median_seconds"]==warm_median
    for case in cfg["cost_scenarios"]:
        steps=case["students"]*case["steps_each"]; builds=case["teacher_builds"]
        rec=host["scenarios"][case["name"]]
        total=cold*builds+warm_median*(steps-builds)
        assert rec["modeled_repeated_instrumented_step_seconds"]==total
        assert rec["modeled_repeated_step_seconds_per_optimizer_step"]==total/steps
    assert all(p["changed_input_key_controls"].values()) and p["cache_entries_evicted"]==4
    return first,{"archived_steps":n_steps,"events_teacher_student_backward_update":event_counts,
                  "dense_post_update":routes["dense_uncached"]["student_post_update_sha256"],
                  "cold_step_seconds":cold,"warm_median_seconds":warm_median}


def main():
    folder=Path(sys.argv[1])
    cfg=json.loads(git("configs/experiments/cost_001_reference.json"))
    raw=(folder/"ledger.json").read_bytes(); ledger=json.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==json.loads((folder/"manifest.json").read_bytes())["ledger.json"]["sha256"]
    assert ledger["actual_qpu_shots"]==ledger["actual_gpu_executions"]==0
    first,physical=cpu(ledger,folder.parent,cfg)
    schedules=device(ledger,first,cfg)
    exact=reconstruct_gradient(cfg["derivative_fixture"])
    g=ledger["ideal_occurrence_gradient_check"]
    error=max(float(np.max(abs(exact-np.array(g[k])))) for k in ("live_vjp","ideal_occurrence_shift_vjp"))
    assert error<1e-13
    print(json.dumps({"ledger_sha256":hashlib.sha256(raw).hexdigest(),"cpu":physical,"conditional":schedules,
                      "independent_exact_matrix_vjp_error":error,"all_coordinate_derivatives":int(exact.size)},
                     indent=2,sort_keys=True))


if __name__=="__main__":
    main()
