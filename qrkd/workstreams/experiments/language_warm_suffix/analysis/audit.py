"""Read the actual paired warm suffix receipts and reproduce the fixed estimand."""

import argparse
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[1]/"language_row_l2"/"analysis"),
              str(HERE.parents[1]/"language_utility"/"analysis")]
from run_suffix import ARCHIVE,ARMS,EXECUTION,FULL,OWNERS,PINS,PREFIX,START_STUDENT,SUFFIX,need
from native_suffix import capacity
from reduce import contrasts,digest,documents,git_blob,take,rows,CONTROLS
from verify import check_article,statistics_for

WITNESS_REF="090a4b3b51a7890a606375bcce0f3984be5d40ef"
WITNESS_PATH="workstreams/tensor_networks/language_warm_suffix/full-suffix.json"
RETURN_RECEIPT="39d1f2a57c8da963c44856a8c0417300d1e268d4"
RETURN_SHA="763a950ee7aa49e8ff16b08402d82cac4a18882bab443068c68e78c9f81dc3ba"
FIRST_PROGRESS=("5fa8103","99bccad62eed31deefeeb758efa859ae16fad4d6d5833aac95f6038a67cc9d45"),(
    "46467ab","68995502a64f1c1fd2b234d94e7377af23e83027e55bf1b4f1ed91e047034ca2")
PEER="handoff/language-minilm-v1/peer/w2-warm-r1-suffix/"
SOURCE_RELEASE="7839af07867257722d69a0bb07abafa159f1dc44"
CPU_RNG="b408c93d5b9120c78ccc45f076a68d06c7067e33c79a5dcdec8159a50e62ff6a"
CUDA_RNG="c74802ca61ae67548d698bb2bf9ecacb52d8eeca38ba320d88f8ea3e279b7753"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def close(a,b):
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)


def score(endpoint,arm,step,docs):
    need(endpoint["arm"]==arm and endpoint["step"]==step and len(endpoint["articles"])==len(docs),
         "Wrong endpoint, dose or article count.")
    data=[check_article(row,doc,OWNERS) for row,doc in zip(endpoint["articles"],docs,strict=True)]
    result=statistics_for(data,docs)
    need(all(close(result[k],endpoint[k]) for k in ("owned_targets","nll_sum","mean_nll","perplexity")),
         "Endpoint aggregate differs from raw article sums.")
    grouped={doc["document_id"]:(doc["owned_targets"],v) for doc,v in zip(docs,data,strict=True)}
    return result,grouped


def restore_state(value,reference):
    restored={k:v for k,v in value.items() if k!="restore_sha256"}
    need(value["restore_sha256"]==digest(restored,ensure_ascii=True)==reference and
         value["source_checkpoint_sha256"]==ARCHIVE and value["student_tensor_sha256"]==START_STUDENT and
         (value["source_step"],value["source_owned_targets"],value["optimizer"]["slot_count"])==(127,32976,76)
         and value["cpu_rng_sha256"]==CPU_RNG and value["cuda_rng_sha256"]==CUDA_RNG,
         "Restored warm donor, optimizer, scaler or RNG fingerprint differs.")
    return value


def audit_steps(trace,charges,witness,arm,trial):
    applied,skips,owned,physical,pairs=0,0,0,0,0
    elapsed=[]
    errors=[]
    amp=None
    memory={"allocated":[],"reserved":[]}
    for local,(row,charge) in enumerate(zip(trace,charges,strict=True),1):
        need(capacity(applied,local-1,skips),"Physical attempt exceeds one arm's authorized cap.")
        w=witness[applied]
        n=w["owned_targets"]
        step=w["step"]
        need(row["logical_step"]==charge["logical_step"]==step and charge["arm"]==arm and
             row["batch_sha256"]==w["batch_sha256"] and row["owned_targets"]==charge["expected_owned_targets"]==n
             and row["physical_attempt_arm"]==local and row["charged_global_attempt"]==charge["global_attempt"],
             "Physical precharge does not match the exact native suffix cursor and masks.")
        v,obs=row["values"],row["observation"]
        relation=v["relation"]
        need((relation is not None)==bool(trial) and v["valid_targets"]==n,"Unexpected native loss route.")
        loss=0.
        k=0
        if relation is not None:
            semantic={key:relation[key] for key in ("keys","pairs","triples")}
            k=len(semantic["pairs"])
            raw=relation["raw_losses"]
            need(digest(semantic)==w["relation_sha256"] and k==w["pair_occurrences"]
                 and set(raw)==({"relation"} if k else set()),"Sparse relation edges or the singleton step differ.")
            loss=raw.get("relation",0.)
        check=(.5*v["task_ce_sum"]+.5*v["kd_sum"])/n+trial*loss
        error=abs(v["objective"]-check)
        need(math.isfinite(error) and error<=1e-6,"The recorded CE/KD/relationship objective does not reconstruct.")
        errors.append(error)
        need(math.isfinite(obs["synchronized_native_step_s"]) and obs["synchronized_native_step_s"]>0,
             "Invalid native per-update wall.")
        elapsed.append(obs["synchronized_native_step_s"])
        for key in memory:
            b,p=obs["allocator_baseline_bytes"][key],obs["allocator_peak_bytes"][key]
            need(type(p) is int and type(b) is int and p>=b>=0,"Invalid allocator baseline/peak.")
            memory[key].append(p)
        before,after=obs["amp_before"],obs["amp_after"]
        if amp is None:
            need(before["scale"]==65536 and before["_growth_tracker"]==127,"Did not begin with the warm AMP state.")
        else:
            need(amp==before,"The native scaler chain has a gap.")
        amp=after
        need(before["scale"]==v["scale_before"] and after["scale"]==v["scale_after"]
             and obs["adam_step_before"]==step-1 and obs["amp_found_inf"],"Invalid pre-step scaler/optimizer evidence.")
        if obs["outcome"]=="applied":
            need(v["optimizer_applied"] is True and obs["optimizer_step_calls"]==1 and obs["adam_step_after"]==step
                 and all(z==0 for _,z in obs["amp_found_inf"]) and obs["rng_restored_after_skip"] is False,
                 "An applied update lacks exactly one Adam callback and counter advance.")
            applied+=1
            owned+=n
            pairs+=k
        else:
            need(obs["outcome"]=="amp_skip" and v["optimizer_applied"] is False and obs["optimizer_step_calls"]==0
                 and obs["adam_step_after"]==step-1 and obs["rng_restored_after_skip"] is True
                 and after["scale"]==before["scale"]*before["backoff_factor"]<before["scale"]
                 and any(z>0 for _,z in obs["amp_found_inf"]),"A retained prefix contains an unverified AMP skip.")
            skips+=1
        physical+=n
    need((applied,owned,pairs)==(127,32779,504 if trial else 0) and len(trace)==applied+skips<=131 and skips<4,
         "Suffix applications, tokens, or treatment support differ.")
    return {"physical_suffix_attempts":len(trace),"applied_suffix_steps":applied,"owned_suffix_targets":owned,
            "physical_fit_target_presentations":physical,"verified_amp_skips":skips,"native_sparse_occurrences":pairs,
            "max_objective_absolute_error":max(errors),"synchronized_fit_wall_s_sum":math.fsum(elapsed),
            "synchronized_fit_wall_s_median":statistics.median(elapsed),
            "peak_gpu_memory_bytes":{key:max(v) for key,v in memory.items()}}


def reduce_return(zip_path,index_path,zip_sha,index_sha):
    manifest=json.loads(take(index_path.read_bytes(),index_sha))
    need(manifest["zip_sha256"]==zip_sha and manifest["zip_bytes"]==zip_path.stat().st_size
         and manifest["execution"]==EXECUTION and manifest["release"]==SOURCE_RELEASE,
         "Wrong returned ZIP.")
    with zip_path.open("rb") as stream:
        need(hashlib.file_digest(stream,"sha256").hexdigest()==zip_sha,"Native return archive SHA differs.")
    with zipfile.ZipFile(zip_path) as packed:
        names=packed.namelist()
        need(len(names)==len(set(names))==len(manifest["members"])==manifest["member_count"] and set(names)==set(manifest["members"]),
             "Missing, duplicate or unindexed native archive members.")
        for name in names:
            recorded=manifest["members"][name]
            with packed.open(name) as item:
                file_sha=hashlib.file_digest(item,"sha256").hexdigest()
            need(packed.getinfo(name).file_size==recorded["bytes"] and file_sha==recorded["sha256"],
                 "Raw native archived metadata differs.")
        return checked_native(packed,manifest)


def checked_native(packed,manifest):
    path=lambda name:EXECUTION+"/"+name
    raw=lambda name:packed.read(path(name))
    read=lambda name:json.loads(raw(name))
    gate_hex=sha(raw("gate.json"))
    released_gate=git_blob(SOURCE_RELEASE,"handoff/language-minilm-v1/warm-r1-suffix/GATE.json",gate_hex)
    need(raw("gate.json")==released_gate,"Returned gate differs from authorized raw bytes.")
    gate=json.loads(released_gate)
    observer=packed.read(EXECUTION+"-supervisor/observer.json")
    outer=json.loads(observer)
    independent_outer=json.loads(git_blob(RETURN_RECEIPT,PEER+"ENDPOINT-RETURN.json",RETURN_SHA))
    result=read("latest-run-status.json")
    identity=read("identity.json")
    launch_plan=read("execution-plan.json")
    ledger=rows(raw("budget.jsonl"))
    launched,closed=ledger[0],ledger[-1]
    need(outer["gate_sha256"]==result["gate_sha256"]==identity["gate_sha256"]==gate_hex
         and outer["exit_code"]==outer["job_active_processes_at_exit"]==0
         and not outer.get("hard_timeout",False) and result["status"]=="complete"
         and outer["release_commit"]==SOURCE_RELEASE and close(outer["elapsed_process_s"],manifest["outer_process_wall_s"])
         and not outer["competing_cpu_observation"]["conflicts"] and not independent_outer["cpu_conflicts"]
         and sha(observer)==independent_outer["observer_sha256"]
         and sha(raw("latest-run-status.json"))==independent_outer["native_terminal_sha256"]
         and result["pid"]==independent_outer["native_pid"]==launched["pid"]
         and close(outer["elapsed_process_s"],independent_outer["outer_wall_s"])
         and (launched["event"],closed["event"],closed["status"])==("launch","exit","complete")
         and all(row["segment"]==launched["segment"] and row["gate_sha256"]==gate_hex for row in ledger)
         and [datetime.fromisoformat(x["utc"]) for x in ledger]==sorted(datetime.fromisoformat(x["utc"]) for x in ledger)
         and not closed["exceeded_allocation"] and 0<closed["total_charged_s"]<=outer["elapsed_process_s"]<=300
         and tuple(r["arm"] for r in result["arms"])==ARMS and result["same_source_restores"]==2
         and result["prior_control_refits"]==result["calibration_anchors"]==0 and closed["evaluation_target_reserve"]==236160,
         "Whole-run closure, device budget or arm order differs.")
    need((identity["prefix_sha256"],identity["suffix_sha256"],identity["full_fit_tape_sha256"],
          identity["development_ownership_sha256"],identity["source_checkpoint_sha256"],identity["seed"])
         ==(PREFIX,SUFFIX,FULL,OWNERS,ARCHIVE,209837) and identity["device"]["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU"
         and all(identity["device"][k]==gate["owner"]["gpu"][k] for k in gate["owner"]["gpu"])
         and identity["native_commit"]=="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
         and identity["teacher_tensor_sha256"]=="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
         and (identity["runtime"]["logical_cpu"],identity["runtime"]["torch"])==(4,"2.7.1+cu118")
         and launch_plan["final_endpoint_step_and_targets_each"]==[254,118080]
         and [r["relation_coefficient"] for r in launch_plan["arms_in_order"]]==[0,4],
         "Binding for native model, initialization, GPU, token owners or warm recipe differs.")
    witness=json.loads(git_blob(WITNESS_REF,WITNESS_PATH,PINS["suffix_witness.json"]))["rows"]
    docs=documents()
    groups={}
    entry_order=[]
    pair_restores=[]
    for item,arm,trial,(first_ref,first_sha) in zip(result["arms"],ARMS,(0.,4.),FIRST_PROGRESS,strict=True):
        root=arm+"/"
        restored=restore_state(read(root+"restore.json"),result["source_restore_sha256"])
        first=json.loads(git_blob(first_ref,PEER+arm+"-FIRST.json",first_sha))
        journal_raw=raw(root+"fit-attempts.jsonl")
        initial_line=journal_raw.splitlines(keepends=True)[0]
        need(first["restore_receipt"]==restored and first["restore_file_sha256"]==sha(raw(root+"restore.json"))
             and first["first_applied_event"]==json.loads(initial_line)
             and first["original_journal_line_sha256"]==sha(initial_line)
             and first["native_pid"]==result["pid"] and first["affinity_at_first_progress_observation"]==[4],
             "Returned restore and first genuine application fail the earlier live provenance check.")
        pair_restores.append(restored)
        fit=read(root+"complete.json")
        need(fit==item and fit["source_restore_sha256"]==restored["restore_sha256"] and
             (fit["source_step"],fit["source_owned_targets"],fit["cumulative_step"],fit["cumulative_owned_targets"],
              fit["relation_coefficient"])==(127,32976,254,65755,trial),
             "Terminal checkpoint dose or restored lineage differs.")
        new=[e for e in ledger if e["event"]=="update_attempt" and e["arm"]==arm]
        post=[e for e in ledger if e["event"]=="evaluation_attempt" and e["arm"]==arm]
        need(len(post)==28 and all((x["logical_step"],x["doc_id"],x["owned_targets"])==
             (254,d["document_id"],d["owned_targets"]) for x,d in zip(post,docs,strict=True)),
             "The scorer charged an endpoint beyond the single fixed 254 cohort.")
        entry_order.extend(new+post)
        counters=audit_steps(rows(journal_raw),new,witness,arm,trial)
        need(all(counters[k]==fit[k] for k in ("physical_suffix_attempts","applied_suffix_steps","owned_suffix_targets",
             "physical_fit_target_presentations","verified_amp_skips","native_sparse_occurrences","peak_gpu_memory_bytes")) and
             all(close(counters[k],fit[k]) for k in ("synchronized_fit_wall_s_sum","synchronized_fit_wall_s_median")),
             "Terminal native counters/wall or peak memory differ from raw optimizer rows.")
        endpoint=read(root+"endpoint-0254.json")
        need(endpoint==fit["endpoint"],"Terminal article endpoint summaries disagree.")
        for i,article in enumerate(endpoint["articles"]):
            need(read(root+f"dev-step-0254/article-{i:02d}.json")==article,"Article sidecar differs from the endpoint aggregate.")
        stat,per_doc=score(endpoint,arm,254,docs)
        groups[arm]={"score":stat,"articles":per_doc,"fit":counters,"checkpoint_sha256":fit["checkpoint_sha256"],
                     "checkpoint_bytes":fit["checkpoint_bytes"],"student_tensor_sha256":fit["student_tensor_sha256"],
                     "restore_wall_s":fit["restore_wall_s"],"whole_arm_wall_s":fit["whole_arm_wall_s"],
                     "synchronized_article_wall_s_sum":math.fsum(a["elapsed_wall_s"] for a in endpoint["articles"]),
                     "whole_scoring_wall_s":fit["whole_scoring_wall_s"],"scoring_peak_gpu_bytes":fit["scoring_peak_gpu_bytes"]}
        need(close(groups[arm]["synchronized_article_wall_s_sum"],fit["synchronized_article_wall_s_sum"]),
             "Native scorer elapsed totals differ.")
    fit_count=sum(v["fit"]["physical_suffix_attempts"] for v in groups.values())
    need(pair_restores[0]==pair_restores[1] and ledger[1:-1]==entry_order and fit_count==
         closed["attempted_updates"]==result["actual_fit_attempts"]<=262 and
         [r["global_attempt"] for r in entry_order if r["event"]=="update_attempt"]==list(range(1,fit_count+1)),
         "The two forked restores or physical precharge order differ.")
    kd,treatment=[groups[a]["articles"] for a in ARMS]
    contrast=contrasts(treatment,kd,docs)
    need(close(contrast["primary_28"]["candidate_minus_control_nats"],independent_outer["paired_r1_minus_kd"]),
         "Independent early endpoint and raw signed NLL differ.")
    exact=[Fraction(treatment[d["document_id"]][1])-Fraction(kd[d["document_id"]][1]) for d in docs]
    total=sum(exact)
    advances=total<=Fraction(-2,100)*118080 and all(total-d<0 for d in exact)
    for panel in contrast.values():
        panel["median_article_delta_nats"]=statistics.median(a["delta_nats_per_owned_target"] for a in panel["per_article"])
    ref,filename,need_sha,_=CONTROLS["ordinary_kd"]
    prefix_stat,_=score(json.loads(git_blob(ref,filename,need_sha)),"ordinary_kd",127,docs)
    scoped={a:{k:v for k,v in group.items() if k!="articles"} for a,group in groups.items()}
    return {"status":"verified_native_warm_pair","source_gate_sha256":gate_hex,"seed":209837,
            "device":identity["device"],"outer_wall_s":outer["elapsed_process_s"],"native_wall_s":closed["total_charged_s"],
            "original_state_manifest":pair_restores[0],"scoped_to_one_seed":True,"previously_used_released_articles":28,
            "arms":scoped,"paired_suffix_r1_minus_ordinary":contrast,"next_comparison_trigger":advances,
            "original_kd_prefix_context":{"prefix_score":prefix_stat,"continued_score":scoped[ARMS[0]]["score"],
              "step254_minus_step127_nats":scoped[ARMS[0]]["score"]["mean_nll"]-prefix_stat["mean_nll"],
              "scope":"one ordinary trajectory, additional dose, no new evaluation at step 127"},
            "retained_checkpoint_binary_bytes_verified":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-zip",required=True,type=Path)
    p.add_argument("--native-index",required=True,type=Path)
    p.add_argument("--zip-sha256",required=True)
    p.add_argument("--index-sha256",required=True)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    result=reduce_return(args.native_zip,args.native_index,args.zip_sha256,args.index_sha256)
    result.update(native_zip_sha256=args.zip_sha256,native_index_sha256=args.index_sha256)
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":result["status"],"output":str(args.output),"sha256":sha(args.output.read_bytes())}))


if __name__=="__main__":
    main()
