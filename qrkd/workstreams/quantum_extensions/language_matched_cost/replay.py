"""Read immutable timing metadata for the five existing seed-209837 terminal fits. Standard library only."""
import argparse
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[3]
SNAP="4d6b6ce6f8828a2761f732a132f95cfdee8763e4"
DIRECTORY={k:"handoff/language-"+f+"-v1/peer/" for k,f in
           (("lu","utility"),("mini","minilm"),("cover","pair-coverage"))}
INDEX={}
DEVICE="e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"
LU_ARMS=("registered_trig_r1","ordinary_kd","candidate_trig_r1")


def add(key,b):
    INDEX[key]={"sha256":sha256(b).hexdigest(),"bytes":len(b)}
    return b


def source(path,ref=SNAP):
    key=ref+":"+path
    return add(key,subprocess.check_output(["git","show",key],cwd=ROOT))


class Archive:
    def __init__(self,kind,archive,receipt):
        self.path=DIRECTORY[kind]+archive
        data=source(self.path)
        index=json.loads(source(DIRECTORY[kind]+receipt))
        bound=index.get("archive") if isinstance(index.get("archive"),dict) else {}
        expected_sha=index.get("zip_sha256") or index.get("archive_sha256") or bound["sha256"]
        expected_size=index.get("zip_bytes") or index.get("archive_bytes") or bound["bytes"]
        assert sha256(data).hexdigest()==expected_sha and len(data)==expected_size
        self.z=ZipFile(BytesIO(data))

    def get(self,suffix):
        names=[n for n in self.z.namelist() if n.endswith("/"+suffix)]
        assert len(names)==1,(self.path,suffix,names)
        return add(SNAP+":"+self.path+"!"+names[0],self.z.read(names[0]))


def rows(raw): return [json.loads(x) for x in raw.splitlines()]


def elapsed_fields(raw):
    # Terminal receipt only. Do not deserialize any outcome value, prediction, article or held-out payload.
    vals=[float(x) for x in re.findall(rb'"elapsed_wall_s"\s*:\s*([.\dEe+-]+)',raw)]
    assert len(vals)==28 and min(vals)>0
    return vals


def get(kind,name): return source(DIRECTORY[kind]+name)


def stats(times):
    return dict(n=len(times),sum_s=math.fsum(times),median_s=statistics.median(times),
                min_s=min(times),max_s=max(times))


def peaks(values):
    v=[x["gpu_memory"]["peak_bytes"] for x in values if "gpu_memory" in x]
    return dict(n=len(v),**({k:max(r[k] for r in v) for k in ("allocated","reserved")} if v else {}))


def utc(r): return datetime.fromisoformat(r["utc"])


def proc(budget,observer):
    start,end=budget[0],budget[-1]
    assert start["event"]=="launch" and end["event"]=="exit" and observer["job_active_processes_at_exit"]==0
    return dict(outer_s=observer["elapsed_process_s"],native_charged_s=end["total_charged_s"],
                exit_code=observer["exit_code"],first_utc=observer["started_utc"],end_utc=observer["finished_utc"],
                charged_attempts=end["attempted_updates"])


def run():
    z1=Archive("lu","native-analysis.zip","NATIVE-ANALYSIS.json")
    z2=Archive("mini","original-failure.zip","ORIGINAL-FAILURE.json")
    z3=Archive("mini","recovery/native-recovery.zip","recovery/NATIVE-RECOVERY.json")
    z4=Archive("cover","native-analysis.zip","NATIVE-ANALYSIS.json")
    mags={"lu":z1,"mini_failed":z2,"mini_recovery":z3,"cover":z4}
    ids={k:json.loads(v.get("identity.json")) for k,v in mags.items()}
    device=ids["lu"]["device"]
    assert all(x["device"]["fingerprint_sha256"]==DEVICE and x["device"]["name"]==device["name"] for x in ids.values())
    j={arm:rows(z1.get(arm+"/optimizer-steps.jsonl")) for arm in LU_ARMS}
    mini="causal_minilm"; cover="covered_trig_r1"
    j[mini]=rows(z3.get(mini+"/optimizer-steps.jsonl"))
    j[cover]=rows(z4.get(cover+"/optimizer-steps.jsonl"))
    failed=rows(z2.get(mini+"/optimizer-steps.jsonl"))
    retry=rows(z3.get("recovery-attempts.jsonl"))
    groups={key:list(q) for key,q in itertools.groupby(retry,key=lambda r:(r["use"],r["values"]["optimizer_applied"]))}
    replay=groups["reconstruct_recorded_prefix",True]
    skip=groups["advance_retained_tape",False]
    new=groups["advance_retained_tape",True]
    assert [r["logical_step"] for r in replay]==list(range(33,46)) and [r["logical_step"] for r in skip]==[46]
    assert all(r["exact_recorded_scientific_trace_match"] for r in replay)
    assert [r["logical_step"] for r in new]==list(range(46,128)) and len(failed)==45
    assert j[mini][:45]==failed and [r["duration_wall_s"] for r in new]==[r["wall_s"] for r in j[mini][45:]]
    b={k:rows(get("lu","evidence/budget.jsonl") if k=="lu" else z.get("budget.jsonl")) for k,z in mags.items()}
    o={k:json.loads(get("lu","evidence/observer.json") if k=="lu" else z.get("observer.json")) for k,z in mags.items()}
    processes={k:proc(b[k],o[k]) for k in mags}
    assert [r["charged_attempts"] for r in processes.values()]==[381,46,96,127]
    assert [r["exit_code"] for r in processes.values()]==[0,1,0,0]
    plan=json.loads(source("handoff/language-utility-v1/runner/compiled-plan.json"))
    tape=plan["workload"]["paired_endpoints"]["127"]["window_tape_sha256"]
    assert plan["seed"]==209837 and plan["arm_order"]==list(LU_ARMS)
    assert [plan["arms"][k]["relation_coefficient"] for k in LU_ARMS]==[.025,0,4]
    assert all(ids[k]["fit_tape_sha256"]==tape for k in ("mini_failed","mini_recovery","cover"))
    assert ids["lu"]["compiled_plan_sha256"]==ids["mini_failed"]["prior_utility_plan_sha256"]==ids["mini_recovery"]["compiled_plan_sha256"]==ids["cover"]["registered_utility_plan_sha256"]
    assert ids["lu"]["model_teacher_sha256"]==ids["mini_failed"]["teacher_tensor_sha256"]==ids["cover"]["model_teacher_sha256"]
    initial=ids["mini_failed"]["student_initialization_sha256"]
    assert ids["cover"]["initialization_sha256"]==initial
    assert [j[k][0]["charged_global_attempt"] for k in LU_ARMS]==[1,128,255]
    # The common boundary is the outer native update duration through CUDA synchronization.
    out={};duration={};valid={};evaluation={}
    for arm,journal in j.items():
        assert [r["step"] for r in journal]==list(range(1,128))
        v=[r["values"] for r in journal]
        assert all(x["optimizer_applied"] is True for x in v)
        valid[arm]=[x["valid_targets"] for x in v]
        assert sum(valid[arm])==32976 and journal[-1]["owned_so_far"]==32976
        duration[arm]=[r["wall_s"] for r in journal]
        assert min(duration[arm])>0
        inner=[x["synchronized_complete_step_wall_s"] for x in v if "synchronized_complete_step_wall_s" in x]
        kind="lu" if arm in LU_ARMS else "mini" if arm==mini else "cover"
        segment="lu" if kind=="lu" else "mini_recovery" if kind=="mini" else "cover"
        term=get(kind,("recovery/" if kind=="mini" else "")+"trials/"+arm+"/complete.json")
        assert re.findall(rb'"initialization_sha256"\s*:\s*"([0-9a-f]{64})"',term)==[initial.encode()]
        evaluation[arm]=elapsed_fields(term)
        events=[x for x in b[segment] if x["event"]=="evaluation_attempt" and x["arm"]==arm]
        assert len(events)==28 and sum(x["owned_targets"] for x in events)==118080
        out[arm]=dict(owned=32976,applied_unique=127,synchronized_outer=stats(duration[arm]),
                      inner_complete=stats(inner) if inner else {"n":0},ms_per_target=1000*math.fsum(duration[arm])/32976,
                      complete_step_gpu_peak_bytes=peaks(v),article_evaluation=stats(evaluation[arm]),
                      evaluation_targets=118080,
                      attributed_unique_update_plus_evaluation_s=math.fsum(duration[arm]+evaluation[arm]))
    assert len({tuple(v) for v in valid.values()})==1
    cal=json.loads(z2.get("calibration.json"))
    calib_s=cal["synchronized_calibration_wall_s"]
    assert len(cal["anchors"])==4 and cal["optimizer_updates"]==0
    def attempt_cost(rr):return dict(count=len(rr),presentations=sum(r["native_physical_presentation_targets"] for r in rr),
                 outer_s=math.fsum(r["duration_wall_s"] for r in rr),
                 inner_s=math.fsum(r["values"]["synchronized_complete_step_wall_s"] for r in rr))
    roles={k:attempt_cost(r) for k,r in (("replay_33_45",replay),("recovery_skip_46",skip),("new_46_127",new))}
    original_46=b["mini_failed"][-2]
    assert original_46["event"]=="update_attempt" and original_46["logical_step"]==46
    other=roles["replay_33_45"]["outer_s"]+roles["recovery_skip_46"]["outer_s"]
    known_phys=math.fsum(duration[mini])+other
    mini_proc=processes["mini_failed"]["outer_s"]+processes["mini_recovery"]["outer_s"]
    mini_charge=32976+roles["replay_33_45"]["presentations"]+roles["recovery_skip_46"]["presentations"]+original_46["expected_owned_targets"]
    assert mini_charge==36846
    mini_details=dict(roles=roles,individually_timed_attempts=141,all_physical_attempts=142,all_optimizer_applications=140,
        charged_training_presentations=mini_charge,fit_calibration_separate=dict(B4s=4,synchronized_s=calib_s),
        original_failed_46=dict(exclusive_clock_s=None,targets=original_46["expected_owned_targets"],
                                budget_attempt_to_native_exit_UTC_span_s=(utc(b["mini_failed"][-1])-utc(original_46)).total_seconds()),
        known_physical_update_wall_s=known_phys,
        retained_checkpoint_lineage_applied_s=math.fsum(duration[mini][:32])+roles["replay_33_45"]["outer_s"]+roles["new_46_127"]["outer_s"],
        complete_physical_timed_peak_bytes=peaks([r["values"] for r in failed+retry]),
        outer_process_total_s=mini_proc,
        unassigned_outer_including_original_failure_s=mini_proc-known_phys-math.fsum(evaluation[mini])-calib_s)
    for arm in j:
        v=out[arm]
        v["ms_per_target_ratio_to_KD"]=v["ms_per_target"]/out["ordinary_kd"]["ms_per_target"]
    cutoff=min(map(math.fsum,duration.values()))
    at={}
    for arm,ds in duration.items():
        count=max(num for num in range(128) if math.fsum(ds[:num])<=cutoff)
        at[arm]=dict(completed_steps=count,owned_targets=sum(valid[arm][:count]))
    # Signed auxiliary measurements from a separate controlled profile.
    pf=json.loads(source("handoff/language-efficiency-v1/profile/RECEIVED.json",
                         "a50fd11270732ce8d95b027499d5290bab5aa4e2"))
    source("workstreams/reviewer/language_efficiency/GPU_REVIEW.md","b37aacd48f5e233efd6f5584a00905dde00c9776")
    for name in ("handoff/language-utility-v1/runner/run.py","handoff/language-minilm-v1/recovery-runner-r2/recover.py",
                 "handoff/language-minilm-v1/runner/run_minilm.py","handoff/language-pair-coverage-v1/runner/run_cover.py",
                 "handoff/language-minilm-v1/peer/STANDING-ACK.json","handoff/language-utility-v1/peer/ACK.json"):
        source(name)
    return dict(device=device,scientific_seed=209837,fit_tape_sha256=tape,initial_student_sha256=initial,methods=out,processes=processes,minilm=mini_details,
        lu_joint_unassigned_outer_s=processes["lu"]["outer_s"]-sum(out[k]["attributed_unique_update_plus_evaluation_s"] for k in LU_ARMS),
        cover_unassigned_outer_s=processes["cover"]["outer_s"]-out[cover]["attributed_unique_update_plus_evaluation_s"],
        total_deduplicated_outer_process_s=math.fsum(r["outer_s"] for r in processes.values()),
        common_applied_update_s_cutoff=cutoff,completed_at_descriptive_common_cutoff=at,
        other_profile=dict(median_within_step_fraction=pf["median_within_step_fraction"],measured_rounds=pf["measured_rounds"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=run()
    if args.out:
        assert args.out.is_dir()
        for filename,payload in (("summary.json",result),("sources.json",INDEX)):
            (args.out/filename).write_bytes((json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
