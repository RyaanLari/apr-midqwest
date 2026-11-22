"""Verify one native warm-permutation result and original historical article comparators."""
from collections import Counter
from datetime import datetime
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import numpy as np
import sys
from unittest.mock import patch
from zipfile import ZipFile

from articles import compare, old_endpoints, git, OLD, OLD_SHA
from source import WIT, MAP, PRODUCER, PKG

WARM_DIR=Path(__file__).resolve().parents[1]/"language_warm_suffix"
sys.path.insert(0,str(WARM_DIR))
from check import tape,digest
spec=importlib.util.spec_from_file_location("previous_warm_terminal",WARM_DIR/"terminal.py")
old_check=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_check)
REVIEW="e645b7069fe1586ccb86aa92a2bcf5ce08dc8981:workstreams/reviewer/language_warm_permutation/PRELAUNCH_REVIEW.json"
ARM="warm_sparse_r1_permuted"
RESTORE="01558f3b1836f3c0583daf8c459010346946fcdda529b3d9664273675c4d3ef4"
PLAN="5366face1726e8544e5512311011948083c79bf62fce9c2bb6ba04b4d5a13519"

def sha(data): return hashlib.sha256(data).hexdigest()
def pbytes(values): return struct.pack("<"+"f"*len(values),*values)


def target_field(plan,bank,capture,actual_journal):
    assert bank["plan_sha256"]==plan["plan_sha256"]==PLAN
    shape = dict(plan)
    del shape["plan_sha256"]
    assert digest(shape)==PLAN
    P=plan["rows"]; T=bank["rows"]; C=capture["rows"]
    assert len(P)==len(T)==len(C)==127 and [r["step"] for r in P]==list(range(128,255))
    assert capture["teacher_fp16_dtype"]=="torch.float16" and capture["device"]=="cuda:0"
    hidden_types={c["hidden_dtype"] for c in C if c["teacher_forward"]}
    assert len(hidden_types)==1 and hidden_types<={"torch.float16","torch.float32"}
    aligned={r["step"]:r["aligned_values"] for r in T}
    oldslots=Counter();newslots=Counter();shift=[];changed=0; b1=0
    check={r["step"]:r for r in T}
    streams=[bytearray(),bytearray()]
    for p,u,c in zip(P,T,C,strict=True):
        assert all(u[k]==v for k,v in p.items())
        n=p["pair_occurrences"];g=p["step"]; donor=p["donor_step"]
        assert c["logical_step"]==g and c["batch_sha256"]==p["batch_sha256"] and c["relation_sha256"]==p["relation_sha256"]
        assert c["source_pair_occurrences"]==n and c["teacher_forward"]==bool(n)
        a=u["aligned_values"];b=u["displaced_values"]
        assert len(a)==len(b)==n and (a[0]==a[2] and b[0]==b[2] if n else g==164)
        if n:
            assert donor!=g and aligned[donor]==b and n==4 and all(0<=x<=1 and math.isfinite(x) for x in a+b)
            changed+=a!=b;b1+=c["source_B1_owned_tokens"];shift.extend(y-x for x,y in zip(a,b))
        else: assert donor is None and a==b==[]
        x,y=pbytes(a),pbytes(b)
        assert c["vector_sha256"]==u["aligned_sha256"]==sha(x) and u["displaced_sha256"]==sha(y)
        assert c["target_dtype"]=="torch.float32"
        streams[0].extend(x);streams[1].extend(y)
        oldslots.update((i,pbytes([v])) for i,v in enumerate(a));newslots.update((i,pbytes([v])) for i,v in enumerate(b))
    assert changed==bank["changed_vectors"]>0 and len(shift)==504 and oldslots==newslots
    assert sorted(pbytes(a) for a in aligned.values())==sorted(pbytes(r["displaced_values"]) for r in T)
    assert len(streams[0])==len(streams[1])==2016
    assert [sha(s) for s in streams]==[bank["aligned_stream_sha256"],bank["displaced_stream_sha256"]]
    assert capture["teacher_forwards"]==126 and capture["target_vectors"]==127 and capture["owned_B1_positions_in_teacher_calls"]==b1
    assert capture["student_forwards"]==capture["optimizer_attempts"]==capture["development_scores"]==0
    for actual in actual_journal:
        row=check[actual["logical_step"]];control=actual["values"]["relation"]["target_control"]
        assert control["native_live_aligned_matches_capture"] and all(control[k]==row[k] for k in ("step","donor_step","aligned_sha256","displaced_sha256"))
    return {"active":126,"teacher_parameter_dtype":capture["teacher_fp16_dtype"],"observed_native_hidden_dtype":list(hidden_types)[0],"target_dtype":"torch.float32","changed_windows":changed,"changed_scalar_occurrences":sum(v!=0 for v in shift),
            "rms_target_change":math.sqrt(math.fsum(v*v for v in shift)/len(shift)),
            "max_abs_target_change":max(map(abs,shift)),"source_and_assigned_marginals_match":True,
            "active_source_B1_owned_positions":b1,"shared_capture_student_forwards":0,"prepass_teacher_forwards":126,
            "prepass_sync_wall_s":capture["elapsed_synchronized_wall_s"],"prepass_GPU_peak_bytes":capture["peak_gpu_bytes"],
            "source_and_assigned_stream_sha256":[sha(v) for v in streams]}


def frozen_strength(bank):
    raw=git("9686437:workstreams/tensor_networks/language_warm_teacher_identity/gram.json")
    assert sha(raw)=="d02f2621dedf55678b62a82477bcbf079a9e1b19d108597d12f01326de2f72f4"
    results=[]
    for anchor in json.loads(raw)["anchors"]:
        step=anchor["anchor_step"]; row=bank["rows"][step-128]
        assert row["step"]==step and row["batch_sha256"]==anchor["batch_sha256"] and row["article_id"]==anchor["first_B1"]
        covariance=np.asarray(anchor["gram"],dtype=np.float64)
        student=np.asarray(anchor["student"],dtype=np.float64)
        # Huber is quadratic on fidelity differences; lambda=4 cancels 1/4 mean.
        # The first edge has two occurrences. Each vector indexes [base, dK1,dK2,dK3].
        coeffs=[]
        for tag in ("aligned_values","displaced_values"):
            target=np.asarray(row[tag],dtype=np.float64)[[0,1,3]]
            coeffs.append(np.r_[0.,(student-target)*[2,1,1]])
        D=np.vstack(([1.,0.,0.,0.],*coeffs))
        dots=D @ covariance @ D.T
        norms=np.sqrt(np.diag(dots))
        assert np.isfinite(dots).all() and (norms>0).all()
        results.append({"step":step,"aligned_to_base_norm":norms[1]/norms[0],
                        "displaced_to_base_norm":norms[2]/norms[0],"displaced_to_aligned_norm":norms[2]/norms[1],
                        "cosine_aligned_to_base":dots[0,1]/(norms[0]*norms[1]),
                        "cosine_displaced_to_base":dots[0,2]/(norms[0]*norms[2]),
                        "cosine_aligned_to_displaced":dots[1,2]/(norms[1]*norms[2])})
    assert [x["step"] for x in results]==[128,129,130,131]
    return {"reference":"prior CPU student values and full-parameter Jacobian Gram at the common original checkpoint; GPU donor values",
            "teacher_bank_only_fitting_rows":True,"four_fitting_anchors":results}


def audit(archive_ref,manifest_ref,gate_ref,canonical):
    data=git(archive_ref); manifest=json.loads(git(manifest_ref));gate_bytes=git(gate_ref);gate=json.loads(gate_bytes)
    reviewed=json.loads(git(REVIEW)); gh=sha(gate_bytes)
    assert gate["status"]=="authorized" and gate["source_sha256"]==reviewed["source_sha256"]
    assert gate["independent_review"]["file_sha256"]==sha(git(REVIEW)) and gate["assignment_sha256"]==PLAN
    assert sha(data)==manifest["zip_sha256"] and len(data)==manifest["zip_bytes"]
    with ZipFile(io.BytesIO(data)) as z:
        names=z.namelist(); assert len(names)==len(set(names))==len(manifest["members"])
        for n in names:
            d=z.read(n);assert {"bytes":len(d),"sha256":sha(d)}==manifest["members"][n]
        def raw(path):
            keys=[k for k in names if k.endswith("/"+path) or k==path]
            assert len(keys)==1,(path,keys)
            return z.read(keys[0])
        load=lambda n:json.loads(raw(n))
        series=lambda n:list(map(json.loads,raw(n).splitlines()))
        assert raw("gate.json")==gate_bytes
        old_data=git(OLD)
        assert sha(old_data)==OLD_SHA
        with ZipFile(io.BytesIO(old_data)) as zz:
            path="W2-WARM-R1-SUFFIX/warm_sparse_r1_lambda4/"
            old_restore=json.loads(zz.read(path+"restore.json"))
            old_first=json.loads(zz.read(path+"fit-attempts.jsonl").splitlines()[0])
        assert load(ARM+"/restore.json")==old_restore and old_restore["restore_sha256"]==RESTORE
        identity=load("identity.json"); status=load("latest-run-status.json"); stage=load("execution-plan.json")
        assert identity["device"]["fingerprint_sha256"]==gate["owner"]["gpu"]["fingerprint_sha256"]
        assert identity["source_checkpoint_sha256"]==old_restore["source_checkpoint_sha256"] and identity["seed"]==209837
        assert identity["suffix_tape_sha256"]==gate["suffix_tape_sha256"] and identity["development_ownership_sha256"]==gate["development_ownership_sha256"]
        assert load("provenance.json")["source_sha256"]==reviewed["source_sha256"] and identity["gate_sha256"]==gh
        assert stage["arm"]==ARM and stage["lambda"]==4 and stage["control_refits"]==0 and stage["development_targets"]==118080 and stage["new_fit_targets"]==32779
        assert status["status"]=="complete" and status["gate_sha256"]==gh and status["historical_control_refits"]==0
        charges=series("budget.jsonl");journal=series(ARM+"/fit-attempts.jsonl")
        ev=[e for e in charges if e["event"]=="evaluation_attempt"]; attempts=[e for e in charges if e["event"]=="update_attempt"]
        assert charges[0]["event"]=="launch" and charges[-1]["event"]=="exit" and charges[-1]["status"]=="complete"
        assert {r["gate_sha256"] for r in charges}=={gh} and not charges[-1]["exceeded_allocation"]
        assert [r["global_attempt"] for r in attempts]==list(range(1,len(attempts)+1)) and 127<=len(attempts)<=131 and len(ev)==28
        assert [r["event"] for r in charges if r["event"] in ("evaluation_attempt","update_attempt")]==["update_attempt"]*len(attempts)+["evaluation_attempt"]*28
        assert {r["arm"] for r in ev+attempts}=={ARM} and charges[-1]["evaluation_target_reserve"]==118080
        out=load(ARM+"/endpoint-0254.json"); complete=load(ARM+"/complete.json")
        assert complete==status["arm"] and complete["source_restore_sha256"]==RESTORE
        batch,truth=tape(canonical)
        # Shared audit expects its second arm to identify coefficient 4.
        with patch.object(old_check,"ARMS",["unused",ARM]):
            result=old_check.check_arm(ARM,journal,attempts,ev,out,complete,batch,truth,load)
        assert all(journal[0]["values"][k]==old_first["values"][k] for k in ("task_ce_sum","kd_sum","valid_targets"))
        bankcheck=target_field(load("assignment-plan.json"),load("target-bank.json"),load("aligned-teacher-capture.json"),journal)
        assert identity["target_bank_file_sha256"]==status["target_bank_sha256"]==sha(raw("target-bank.json"))
        witness=load("same-assignment-fit-only.json")
        for key in ("raw_scalar_error","signed_raw_hidden_vjp_max_error","full_parameter_weighted_vjp_max_error"):
            assert 0<=witness[key]<=3e-7
        assert witness["state_unchanged"] and witness["scalar_uses_original_teacher_vector"] and witness["step"]==128 and witness["active_raw_parameter_coordinates_compared"]>0
        assert witness["teacher_forwards"]==witness["student_forwards"]==1 and witness["optimizer_updates"]==witness["scored_targets"]==0
        score=compare(out,[load(f"{ARM}/dev-step-0254/article-{i:02d}.json") for i in range(28)])
        outer=load("observer.json"); wall=outer["elapsed_process_s"]
        assert outer["gate_sha256"]==gh and outer["exit_code"]==0 and not outer["hard_timeout"] and outer["job_active_processes_at_exit"]==0
        assert 0<charges[-1]["total_charged_s"]<=wall<=300 and 0<=wall-(datetime.fromisoformat(outer["finished_utc"])-datetime.fromisoformat(outer["started_utc"])).total_seconds()+.1<.2
        result.update({"whole_peer_process_s":wall,"charged_budget_s":charges[-1]["total_charged_s"],"standing_wave_after_s":gate["limits"]["campaign_prior_gpu_s"]+wall})
        return {"archive_ref":archive_ref,"sha256":sha(data),"verified_native_files":len(names),"gate_ref":gate_ref,"gate_sha256":gh,
                "same_full_warm_restore":RESTORE,"same_assignment_witness":witness,"donor_target_evidence":bankcheck,
                "historical_frozen_strength":frozen_strength(load("target-bank.json")),"actual_fit_and_cost":result,"articles":score}

if __name__=="__main__":
    archive,manifest,gate,root,out=sys.argv[1:]
    answer=audit(archive,manifest,gate,Path(root))
    Path(out).write_bytes((json.dumps(answer,indent=2,allow_nan=False)+"\n").encode())
