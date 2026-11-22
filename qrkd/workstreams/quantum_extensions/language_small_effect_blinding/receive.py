"""CPU2 receiver. Raw signatures, files and model outcomes stay on the local escrow host."""
import argparse
import json
import math
from pathlib import Path
import sys
from blind import (ARMS, PANEL, PRIOR, REFERENCE_SHA, ROSTER_SHA, SCHEMA, STUDY, TAPE, THRESHOLD_SHA,
                   Invalid, blind_release, canonical, decode, endpoint, known, number, require, sha)
from custody import Escrow, write_once
from export import validate_public

HERE=Path(__file__).resolve().parent
TEACHER="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
WITNESS="837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
OBJECTIVE="73990f8228c2e46895946956dd579f386c46deef6b40adf33a16fa1bfc4b179f"
EXACT="05c47c1ced890d158caa391105ce80e7223d71b85b50e4a0ed39a379a4328c8c"
REG="8544cbc4b29185978f7966b3c4d8bb6545b9dcedc8c430f7eb2f098998686fdc"
PILOT="03ff4ce5585a92e2c4e15293354c8e133f3ce1d156d1826732c3f1636bf61490"


def file_source():
    files={name:sha((HERE/name).read_bytes()) for name in ("blind.py","custody.py","export.py","receive.py","reference.json")}
    return sha(canonical(files))


def journal_private(buf,arm,steps,report,sequence):
    records=[decode(b) for b in buf.splitlines()]
    require(len(records)==report["physical_attempts"] and 127<=len(records)<=130)
    position=0
    used=0
    for i,r in enumerate(records,1):
        require(position<127)
        w=steps[position];v=r["values"];o=r["observation"]
        require(r["logical_step"]==w["step"]==position+1 and r["arm_attempt"]==i)
        require(r["owned_targets"]==w["owned_targets"]==v["valid_targets"] and r["batch_sha256"]==w["batch_sha256"])
        require(r["reference_relation_sha256"]==w["relation_sha256"] and r["pair_occurrences"]==(w["pair_occurrences"] if arm==ARMS[1] else 0))
        semantic=v["relation"]
        if arm==ARMS[0]:
            require(semantic is None)
        else:
            require(sha(canonical({k:semantic[k] for k in ("keys","pairs","triples")}))==w["relation_sha256"])
        require(o["adam_step_before"]==position)
        if o["outcome"]=="applied":
            require(v["optimizer_applied"] is True and o["optimizer_step_calls"]==1 and o["adam_step_after"]==position+1)
            position+=1
        else:
            require(o["outcome"]=="amp_skip" and v["optimizer_applied"] is False and o["optimizer_step_calls"]==0
                    and o["adam_step_after"]==position and bool(o["retry_rng_hashes"]))
        require(r["charged_attempt"]==len(sequence)+1)
        sequence.append((report["label"],r["logical_step"],r["owned_targets"],r["charged_attempt"]))
        used+=r["owned_targets"]
    require(position==127 and len(records)-position==report["verified_amp_skips"] and used==report["physical_training_target_presentations"])


def inspect_pair(store,row,item,public,seeds,steps,ref,sequence,expected_init):
    seed=row["master_seed"]
    prefix=f"escrow/seed-{seed}/"
    require(item["seed"]==seed and seed not in (209837,209849))
    seal=store.json(prefix+"seal.json",item["seal_sha256"])
    require((seal["seed"],seal["index"],seal["arm_order"])==(seed,row["index"],row["arm_order"]))
    require(seal["fit_tape_sha256"]==TAPE and seal["development_ownership_sha256"]==PANEL and seal["teacher_sha256"]==TEACHER)
    h=seal["paired_initial_state_sha256"]
    start=store.json(prefix+"initial-state.json",h)
    init=start["student_initialization_sha256"]
    require(init==seal["initialization_sha256"] and init not in seeds)
    require(expected_init["master_seed"]==seed and expected_init["index"]==row["index"])
    require(init==expected_init["native_student_tensor_sha256"] and start["rng"]["cpu"]==expected_init["native_cpu_rng_sha256_after_paired_dropout_seed"] and bool(start["rng"]["cuda"]))
    seeds.add(init)
    require(start["seed"]==seed and start["initialization_seed"]==row["initialization_seed"] and start["dropout_seed"]==row["dropout_seed"])
    require(start["cold_start"] is True and start["checkpoint_donor"] is None and start["optimizer_empty"] is True and bool(start["rng"]))
    totals={}
    for arm,line in zip(row["arm_order"],public,strict=True):
        label=f"seed-{seed}/{arm}"
        f=prefix+arm+"/"
        report=store.json(f+"complete.json",seal["arm_complete_sha256"][arm])
        require(all(report[k]==v for k,v in line.items()))
        require(report["arm"]==arm and report["seed"]==seed and report["label"]==label and report["coefficient"]==(0 if arm==ARMS[0] else .025))
        require(report["owned_training_targets"]==32976 and report["scientific_updates"]==127 and report["owned_development_targets"]==118080)
        require(report["fit_tape_sha256"]==TAPE and report["ownership_sha256"]==PANEL and report["initialization_sha256"]==init and report["teacher_sha256"]==TEACHER)
        require(report["relation_occurrences"]==(0 if arm==ARMS[0] else 507))
        require(store.json(f+"restore.json",report["initial_state_sha256"])==start)
        training=store.json(f+"fit-receipt.json")
        require(all(report[k]==v for k,v in training.items()) and len(training)>=20)
        store.stream(f+"student.latest.pt",report["checkpoint_sha256"],report["checkpoint_bytes"])
        journal_private(store.read(f+"fit-attempts.jsonl",report["fit_attempts_sha256"]),arm,steps,report,sequence)
        retained=store.json(f+"endpoint-0127.json",report["endpoint_sha256"])
        require(len(report["article_sha256"])==28)
        sidecars=[store.json(f+f"dev-step-0127/article-{i:02d}.json",checksum) for i,checksum in enumerate(report["article_sha256"])]
        require(retained["articles"]==sidecars)
        totals[arm]=endpoint(retained,label,ref)
    require(set(totals)==set(ARMS))
    return totals[ARMS[0]],totals[ARMS[1]]


def validate_meter(m,status,gate_sha):
    # This score-free receipt is independently bound to the sole supervisor/peer Job record by CPU2.
    require(m["schema"]=="W2-SMALL-R1-P8-charge-v1" and m["gate_sha256"]==gate_sha)
    require(m["native_pid"]==status["pid"] and m["native_status_sha256"] and m["outer_job_sha256"])
    require(m["process_exit_code"]==0 and m["all_pilot_invocations"]==1 and m["complete"] is True)
    wall=number(m["all_pilot_gpu_wall_s"])
    prior=number(m["non_pilot_wave_charged_s"])
    reserved=number(m["other_outstanding_reservations_s"])
    require(wall>=number(status["native_invocation_wall_s"]) and prior>=PRIOR)
    return dict(pilot_wall=wall,prior=prior,other_reserved=reserved)


def receive(store,roster,threshold,ref,gate_sha,meter,outer_bytes,process_bytes,initial):
    gate=store.json("gate.json",gate_sha)
    require(gate["execution_id"]==STUDY and gate["status"]=="authorized" and gate["roster_sha256"]==ROSTER_SHA)
    require(gate["fit_tape_sha256"]==TAPE and gate["development_ownership_sha256"]==PANEL and gate["registration_sha256"]==REG and gate["pre_pilot_sha256"]==PILOT)
    require(gate["private_local_endpoint_escrow"] is True and gate["protected_lanes"] is False and gate["max_invocations"]==1)
    status_bytes=store.read("public-status.json",meter["native_status_sha256"])
    status=decode(status_bytes)
    require(status["execution_id"]==STUDY and status["status"]=="complete" and status["development_values_released"] is False and status["gate_sha256"]==gate_sha)
    require(status["pairs_completed"]==8 and status["arms_completed"]==16 and len(status["pairs"])==8 and len(status["sealed_arms"])==16)
    require(sha(outer_bytes)==meter["outer_job_sha256"])
    require(sha(process_bytes)==meter["process_sha256"])
    outer=decode(outer_bytes);process=decode(process_bytes)
    require(outer["gate_sha256"]==process["gate_sha256"]==gate_sha and process["native_pid"]==status["pid"])
    if "native_pid" in outer:
        require(outer["native_pid"]==status["pid"])
    require(outer["exit_code"]==0 and not outer["hard_timeout"] and outer["job_active_processes_at_exit"]==0
            and outer.get("wall_cap_s",outer.get("total_wall_cap_s"))==1200 and outer["started_utc"]<outer["finished_utc"])
    require(number(outer["elapsed_process_s"])==number(meter["all_pilot_gpu_wall_s"]) and outer["launcher_pid"]>0)
    meter_args=validate_meter(meter,status,gate_sha)
    identity=store.json("identity.json")
    require(identity["source_sha256"]==gate["source_sha256"]==status["source_sha256"] and identity["gate_sha256"]==gate_sha)
    require(identity["teacher_sha256"]==TEACHER and identity["dependencies"]["objective"]==OBJECTIVE and identity["dependencies"]["exact_route"]==EXACT)
    require(identity["fitting_tape_donor"]==209837 and identity["fit_tape_sha256"]==TAPE and identity["development_ownership_sha256"]==PANEL and identity["roster_sha256"]==ROSTER_SHA)
    require(roster["roster_sha256"]=="fa50b06b4be86bf9bf4c20eed977b28d04570f109c01a4e82e8ecc1a2786cc18")
    steps=store.json("fit-witness.json",WITNESS)["steps"]
    plan=store.json("registered-pilot-plan.json")
    require(plan["ordered_pilot"]==roster["pilot"] and plan["shared_fit_tape_sha256"]==TAPE and plan["development_ownership_sha256"]==PANEL)
    require(sum(x["owned_targets"] for x in steps)==32976 and sum(x["pair_occurrences"] for x in steps)==507)
    sequence=[];seeds=set();pairs=[];validation=[]
    for i,row in enumerate(roster["pilot"]):
        pairs.append(inspect_pair(store,row,status["pairs"][i],status["sealed_arms"][2*i:2*i+2],seeds,steps,ref,sequence,initial["rows"][i]))
        for arm in row["arm_order"]:
            validation.extend((f"seed-{row['master_seed']}/{arm}",127,x["id"],x["owned"]) for x in ref["articles"])
    ledger=[decode(b) for b in store.read("budget.jsonl").splitlines()]
    require(ledger[0]["event"]=="launch" and ledger[-1]["event"]=="exit" and ledger[-1]["status"]=="complete")
    require(all(r["gate_sha256"]==gate_sha for r in ledger))
    require([(r["arm"],r["logical_step"],r["expected_owned_targets"],r["global_attempt"]) for r in ledger if r["event"]=="update_attempt"]==sequence)
    require([(r["arm"],r["logical_step"],r["doc_id"],r["owned_targets"]) for r in ledger if r["event"]=="evaluation_attempt"]==validation)
    require(len(sequence)==status["physical_attempts_precharged"] and status["development_targets_precharged"]==16*118080)
    store.record("external/process.json",sha(process_bytes),len(process_bytes))
    store.record("external/supervisor.json",sha(outer_bytes),len(outer_bytes))
    store.record("external/charge-counters.json",sha(canonical(meter)),len(canonical(meter)))
    result=blind_release(pairs,threshold,{"escrow_sha256":store.seal(),"source_sha256":file_source()},meter_args)
    return validate_public(result,threshold,file_source())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("escrow-root","roster","thresholds","gate-sha256","meter","meter-sha256","outer-job","process","initialization","release"):
        parser.add_argument("--"+key,required=True)
    args=parser.parse_args()
    try:
        require(Path(args.release).resolve()!=Path(args.escrow_root).resolve() and not Path(args.release).resolve().is_relative_to(Path(args.escrow_root).resolve()))
        ref=known((HERE/"reference.json").read_bytes(),REFERENCE_SHA)
        t=known(Path(args.thresholds).read_bytes(),THRESHOLD_SHA)
        roster=known(Path(args.roster).read_bytes(),ROSTER_SHA)
        m=known(Path(args.meter).read_bytes(),args.meter_sha256)
        initial=known(Path(args.initialization).read_bytes(),"f91bcd06ccaa3c6f6dc874f30e6475108240ec369d5165e60274113fba4d45a4")
        result=receive(Escrow(args.escrow_root),roster,t,ref,args.gate_sha256,m,Path(args.outer_job).read_bytes(),Path(args.process).read_bytes(),initial)
        write_once(args.release,result)
        print("masked_release_written")
        return 0
    except Exception:
        # Do not echo file names, paths, payloads, values, or private stack traces.
        print(json.dumps({"schema":SCHEMA,"status":"no_selection_incomplete_or_integrity_failure","confirmation_n":0}))
        return 2


if __name__=="__main__":
    raise SystemExit(main())
