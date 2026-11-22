"""Verify the actual one-arm warm permutation archive and reproduce its paired contrasts."""

import argparse
from collections import Counter
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
import math
from pathlib import Path
import struct
import sys
import zipfile

HERE=Path(__file__).resolve().parent
WARM_AUDIT=HERE.parents[1]/"language_warm_suffix"/"analysis"/"audit.py"
spec=importlib.util.spec_from_file_location("frozen_producer_warm_raw_checks",WARM_AUDIT)
warm=importlib.util.module_from_spec(spec)
spec.loader.exec_module(warm)
EXECUTION="W2-WARM-PERM-R1"
ARM="warm_sparse_r1_permuted"
RELEASE="22196d36fba579c5ce888e782dda37da0e1a38d1"
ACTUAL_PEER="f3d3c867ca65bbd58615af3cd5eae2002fe760aa"
ACTUAL_PEER_ENDPOINT="a1232ebc77ceaeddc741b7a9d3953a5743d5b0963f0897f9888b29fa84e5111c"
ASSIGNMENT="5366face1726e8544e5512311011948083c79bf62fce9c2bb6ba04b4d5a13519"
RESTORE="01558f3b1836f3c0583daf8c459010346946fcdda529b3d9664273675c4d3ef4"
PLAN_REF="44d3399841cf590b9fc2f15bda2a8783ce8b696e"
PLAN_PATH="workstreams/tensor_networks/language_warm_permutation/plan.json"
PLAN_BYTES="d78315bcb062abcd881f52bb8bd2dcbe333f5334c5f6084b8edaf768c19b0240"
CONTROL_REF="ad1ea402164e3f173fa5996db9108fa203407b22"
CONTROL_PATH="handoff/language-minilm-v1/peer/w2-warm-r1-suffix/native-analysis.zip"
CONTROL_ZIP="783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225"
CONTROLS={
    "warm_ordinary_kd":"686d8b524bd54848188841272da6cb263e8b655946d0c7786cdb4cce0bb513c3",
    "warm_sparse_r1_lambda4":"b28b9ed102be6a0843cfa7d9b76bb6a184d4be04257ea19a36f075775ebeac8f"
}


def need(ok,why):
    if not ok:
        raise ValueError(why)


def check_index(native_file,index_file,zip_sha,index_sha):
    index=json.loads(warm.take(index_file.read_bytes(),index_sha))
    data=warm.take(native_file.read_bytes(),zip_sha)
    claimed=index["archive"] if "archive" in index else {"bytes":index["zip_bytes"],"sha256":index["zip_sha256"]}
    need(len(data)==claimed["bytes"] and zip_sha==claimed["sha256"],"Returned ZIP inventory differs.")
    pack=zipfile.ZipFile(BytesIO(data))
    names=pack.namelist()
    items=index["members"]
    need(len(names)==len(items)==len(set(names)) and set(names)==set(items),"Duplicate, missing or extra archived native member.")
    for name in names:
        original=pack.read(name)
        need(len(original)==items[name]["bytes"] and sha256(original).hexdigest()==items[name]["sha256"],
             "Archived native member bytes or CRC differ.")
    return pack,index


def vector(seq):
    need(all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in seq),"Invalid FP32 fidelity target.")
    return struct.pack("<"+"f"*len(seq),*seq)


def bank_check(bank,capture,plan):
    expected=json.loads(warm.git_blob(PLAN_REF,PLAN_PATH,PLAN_BYTES))
    need(plan==expected and plan["plan_sha256"]==ASSIGNMENT==bank["plan_sha256"],"Frozen bijection differs.")
    aligned={}
    received={}
    active=[]
    for target,draw,row in zip(plan["rows"],capture["rows"],bank["rows"],strict=True):
        step=target["step"]
        need(all(row[k]==v for k,v in target.items()) and draw["logical_step"]==step and
             draw["batch_sha256"]==row["batch_sha256"] and draw["relation_sha256"]==row["relation_sha256"],
             "Teacher prepass, donor plan or native fit mask/identity differ.")
        a,d=row["aligned_values"],row["displaced_values"]
        n=target["pair_occurrences"]
        need(len(a)==len(d)==n and draw["teacher_forward"] is bool(n) and
             draw["source_pair_occurrences"]==n and bool(n)==(step!=164) and
             (n==0 or (a[0]==a[2] and d[0]==d[2] and row["donor_step"]!=step)) and
             (n!=0 or row["donor_step"] is None),"Native duplicate/empty graph or deranged donors differ.")
        aligned[step]=vector(a)
        received[step]=vector(d)
        need(sha256(aligned[step]).hexdigest()==row["aligned_sha256"]==draw["vector_sha256"]
             and sha256(received[step]).hexdigest()==row["displaced_sha256"],
             "Prepass score bytes or dispatched vector differs.")
        if n:
            active.append(row)
    need(len(active)==bank["active"]==capture["teacher_forwards"]==126 and
         len(aligned)==capture["target_vectors"]==127 and
         capture["student_forwards"]==capture["optimizer_attempts"]==capture["development_scores"]==0 and
         capture["teacher_fp16_dtype"]=="torch.float16",
         "A target-capture charge or original FP16 precision differs.")
    need({r["donor_step"] for r in active}=={r["step"] for r in active} and
         all(received[r["step"]]==aligned[r["donor_step"]] for r in active)
         and Counter(aligned.values())==Counter(received.values()) and
         bank["vector_marginals_equal"] and bank["edge_role_marginals_equal"],
         "The displaced bank is not the one registered bitwise vector bijection.")
    changed=sum(aligned[k]!=received[k] for k in aligned)
    cross=sum(r["article_id"]!=r["donor_article_id"] for r in active)
    need(changed==bank["changed_vectors"] and cross==bank["cross_article"]==111,
         "Bank change and cross-article counts differ.")
    return {"active_windows":126,"empty_step":164,"cross_article":cross,"numeric_vectors_changed":changed,
            "occurrences_once_per_role":504,"captured_fp32_bytes":sum(map(len,aligned.values())),
            "native_teacher_prepass_seconds":capture["elapsed_synchronized_wall_s"],
            "teacher_only_forward_calls":capture["teacher_forwards"],"observed_gpu_peak_bytes":capture["peak_gpu_bytes"]}


def receive(pack,index):
    prefix=EXECUTION+"/"
    raw=lambda lit:pack.read(prefix+lit)
    read=lambda lit:json.loads(raw(lit))
    gate=read("gate.json")
    gh=sha256(raw("gate.json")).hexdigest()
    bound=warm.git_blob(RELEASE,"handoff/language-minilm-v1/w2-warm-perm-r1/GATE.json",gh)
    need(bound==raw("gate.json"),"Returned positive gate differs.")
    outer=json.loads(pack.read(EXECUTION+"-supervisor/observer.json"))
    result=read("latest-run-status.json")
    charges=warm.rows(raw("budget.jsonl"))
    wall=outer["elapsed_process_s"]
    need(result["gate_sha256"]==outer["gate_sha256"]==gh and outer["job_active_processes_at_exit"]==0 and
         0<charges[-1]["total_charged_s"]<=wall<=300 and
         charges[0]["event"]=="launch" and charges[-1]["event"]=="exit" and
         charges[-1]["status"]==result["status"] and
         all(r["segment"]==charges[0]["segment"] and r["gate_sha256"]==gh for r in charges) and
         [datetime.fromisoformat(r["utc"]) for r in charges]==sorted(datetime.fromisoformat(r["utc"]) for r in charges),
         "Native Job closure, charges, status or 300s physical cap differs.")
    meter={"outer_s":wall,"native_s":charges[-1]["total_charged_s"],"exit_code":outer["exit_code"],
           "physical_attempts_charged":charges[-1]["attempted_updates"],
           "development_targets_precharged":charges[-1]["evaluation_target_reserve"],"device":gate["owner"]["gpu"]}
    if result["status"]!="complete":
        return {"status":result["status"],"gate_sha256":gh,"actual_native_meter":meter,
                "native_failure":result,"interpretable_paired_endpoint":False}
    external=json.loads(warm.git_blob(ACTUAL_PEER,
         "handoff/language-minilm-v1/peer/w2-warm-perm-r1/ENDPOINT-RETURN.json",ACTUAL_PEER_ENDPOINT))
    need(external["experiment"]==EXECUTION and external["status"]=="native terminal complete; matched article check" and result["status"]=="complete" and
         external["gate_sha256"]==gh and external["native_release"]==RELEASE and
         external["process_pid"]==charges[0]["pid"]==result["pid"] and
         external["exit_code"]==external["active_processes_at_exit"]==0 and not external["competing_cpu_observation"]["conflicts"] and
         external["native_terminal_sha256"]==sha256(raw("latest-run-status.json")).hexdigest() and
         external["outer_s"]==wall==index["outer_process_wall_s"],"Independent Job/endpoint provenance differs.")
    identity=read("identity.json")
    need(outer["exit_code"]==0 and not outer.get("hard_timeout",False) and result["historical_control_refits"]==0
         and identity["gate_sha256"]==gh and identity["assignment_sha256"]==ASSIGNMENT
         and identity["source_checkpoint_sha256"]==warm.ARCHIVE
         and identity["development_ownership_sha256"]==warm.OWNERS and identity["suffix_tape_sha256"]==warm.SUFFIX
         and identity["teacher_tensor_sha256"]=="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
         and identity["target_bank_file_sha256"]==sha256(raw("target-bank.json")).hexdigest(),
         "Wrong source, bank, teacher, evaluator or hard timeout.")
    bank=read("target-bank.json")
    bank_stat=bank_check(bank,read("aligned-teacher-capture.json"),read("assignment-plan.json"))
    first=read("same-assignment-fit-only.json")
    need(first["step"]==128 and first["state_unchanged"] and first["optimizer_updates"]==first["scored_targets"]==0
         and first["teacher_forwards"]==first["student_forwards"]==1 and
         max(first[k] for k in ("raw_scalar_error","signed_raw_hidden_vjp_max_error","full_parameter_weighted_vjp_max_error"))<=3e-7,
         "Original same-assignment verification does not bind the controlled fit.")
    restore=warm.restore_state(read(ARM+"/restore.json"),RESTORE)
    controls=warm.git_blob(CONTROL_REF,CONTROL_PATH,CONTROL_ZIP)
    with zipfile.ZipFile(BytesIO(controls)) as original:
        for item in CONTROLS:
            root="W2-WARM-R1-SUFFIX/"+item+"/restore.json"
            need(json.loads(original.read(root))==restore,"New arm restored a different initial warm state.")
        control={name:json.loads(warm.take(original.read("W2-WARM-R1-SUFFIX/"+name+"/endpoint-0254.json"),h))
                 for name,h in CONTROLS.items()}
    expected=json.loads(warm.git_blob(warm.WITNESS_REF,warm.WITNESS_PATH,warm.PINS["suffix_witness.json"]))["rows"]
    updates=[r for r in charges if r["event"]=="update_attempt"]
    evals=[r for r in charges if r["event"]=="evaluation_attempt"]
    need(charges[1:-1]==updates+evals and [q["global_attempt"] for q in updates]==list(range(1,len(updates)+1)),
         "Ledger must charge a single ordered fit followed by a single evaluation.")
    journal=warm.rows(raw(ARM+"/fit-attempts.jsonl"))
    scientific=warm.audit_steps(journal,updates,expected,ARM,4.)
    vectors={r["step"]:r for r in bank["rows"]}
    for row in journal:
        key=vectors[row["logical_step"]]
        data=row["values"]["relation"]["target_control"]
        need(data["native_live_aligned_matches_capture"] is True and
             all(data[k]==key[k] for k in ("step","donor_step","aligned_sha256","displaced_sha256")),
             "Charged update lacks a live original-bank recheck or used the wrong donor.")
    intact_step=json.loads(warm.git_blob("46467ab","handoff/language-minilm-v1/peer/w2-warm-r1-suffix/warm_sparse_r1_lambda4-FIRST.json",
                                           "68995502a64f1c1fd2b234d94e7377af23e83027e55bf1b4f1ed91e047034ca2"))
    first_trained=journal[0]["values"]
    need(all(first_trained[key]==intact_step["first_applied_event"]["values"][key]
             for key in ("task_ce_sum","kd_sum","valid_targets")),"Native first full B4 ordinary CE or teacher KD changed.")
    docs=warm.documents()
    need(len(evals)==28 and all((v["arm"],v["logical_step"],v["doc_id"],v["owned_targets"])
        ==(ARM,254,d["document_id"],d["owned_targets"]) for v,d in zip(evals,docs,strict=True))
         and meter["development_targets_precharged"]==118080 and meter["physical_attempts_charged"]==len(updates),
         "Unexpected newly scored owner set or dose.")
    e=read(ARM+"/endpoint-0254.json")
    fit=read(ARM+"/complete.json")
    need(e==fit["endpoint"] and fit==result["arm"] and fit["source_restore_sha256"]==RESTORE and
         all(fit[key]==scientific[key] for key in ("physical_suffix_attempts","applied_suffix_steps","owned_suffix_targets",
            "physical_fit_target_presentations","verified_amp_skips","native_sparse_occurrences","peak_gpu_memory_bytes")),
         "Preserved checkpoint and aggregate meters do not agree.")
    for i,r in enumerate(e["articles"]):
        need(read(ARM+f"/dev-step-0254/article-{i:02d}.json")==r,"A per-article original sidecar differs.")
    stat,raw_articles=warm.score(e,ARM,254,docs)
    comparisons={}
    for name,endpoint in control.items():
        prior,items=warm.score(endpoint,name,254,docs)
        comparisons[name]=warm.contrasts(raw_articles,items,docs)
        comparisons[name]["control_nll_ppl"]=prior
    intact=warm.score(control["warm_sparse_r1_lambda4"],"warm_sparse_r1_lambda4",254,docs)[1]
    total=sum(Fraction(raw_articles[d["document_id"]][1])-Fraction(intact[d["document_id"]][1]) for d in docs)
    substantial=total<=-Fraction(1,100)*118080
    need(external["native_checkpoint_sha256"]==fit["checkpoint_sha256"] and
         external["physical_attempts"]==scientific["physical_suffix_attempts"] and external["applied"]==127 and
         external["evaluated_articles"]==28 and external["evaluated_targets"]==118080 and
         external["substantial_attenuation"] is substantial and math.isclose(stat["mean_nll"],external["loss"],rel_tol=1e-12),
         "Derived endpoint, attenuation disposition or returned checkpoint differs from the signed receipt.")
    return {"status":"verified_complete","gate_sha256":gh,"seed":209837,"original_restore_sha256":RESTORE,
            "native_meter":meter,"target_bank":bank_stat,"fit_only_identity_witness":first,
            "native_scientific_fit":scientific,"native_scoring_elapsed_s":fit["whole_scoring_wall_s"],
            "native_scorer_peak_bytes":fit["scoring_peak_gpu_bytes"],"checkpoint_sha256":fit["checkpoint_sha256"],
            "checkpoint_binary_checked":False,"absolute_score":stat,"paired_contrasts":comparisons,
            "meets_registered_substantial_attenuation":substantial,
            "scope":"one seed, one preregistered fixed bijection and reused public validation cohort"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("archive","index","output"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--zip-sha",required=True)
    p.add_argument("--index-sha",required=True)
    args=p.parse_args()
    opened,manifest=check_index(args.archive,args.index,args.zip_sha,args.index_sha)
    with opened:
        result=receive(opened,manifest)
    result.update(original_archive_sha256=args.zip_sha,original_index_sha256=args.index_sha)
    with args.output.open("x",encoding="utf8",newline="\n") as out:
        out.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":result["status"],"sha256":sha256(args.output.read_bytes()).hexdigest()}))


if __name__=="__main__":
    main()
