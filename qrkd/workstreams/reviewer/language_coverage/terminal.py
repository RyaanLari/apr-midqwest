"""Verify the returned original GPU archive and write one independent terminal result."""
import argparse
from datetime import datetime
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

from audit import ARM, RELEASE, TAPE, comparisons, fit_check, fit_reference, git


def check(root, spec):
    prefix=spec.rsplit("/",1)[0]+"/"
    release=json.loads(git(RELEASE+"LAUNCH.json"))
    gate_raw=git(RELEASE+"GATE.json")
    assert gate_raw==git("6b447e0236824e66f83feccc163ed7c1a1e22162:research/protocols/W2-COVER-R1-gate.json")
    reg=git("0ca0d7dff6a447d45a6224726a1b24cef742626e:research/protocols/W2-COVER-R1-registration.json")
    gate=json.loads(gate_raw)
    assert sha256(reg).hexdigest()==gate["registration_file_sha256"]
    gate_sha=sha256(gate_raw).hexdigest()
    assert gate_sha==release["gate_sha256"]
    for path,h in gate["source_sha256"].items():
        assert sha256(git(RELEASE+"runner/"+path)).hexdigest()==h
    delivery=json.loads(git(prefix+"COMPLETE.json"))
    assert delivery["status"]=="complete"
    for name,d in delivery["payload"].items():
        raw=git(prefix+name)
        assert (len(raw),sha256(raw).hexdigest())==(d["bytes"],d["sha256"])
    raw=git(spec)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        assert len(names)==len(set(names))
        index=json.loads(git(prefix+"NATIVE-ANALYSIS.json"))
        assert index["archive"]=={"bytes":len(raw),"sha256":sha256(raw).hexdigest()}
        assert set(names)==set(index["members"]) and len(names)==index["member_count"]
        for name in names:
            v=z.read(name)
            assert index["members"][name]=={"bytes":len(v),"sha256":sha256(v).hexdigest()}
        def find(suffix):
            match=[k for k in names if k.endswith("/"+suffix) or k==suffix]
            assert len(match)==1, (suffix,match)
            return z.read(match[0])
        def read(suffix):
            return json.loads(find(suffix))
        def records(suffix):
            return list(map(json.loads,find(suffix).splitlines()))
        assert find("gate.json")==gate_raw
        ident=read("identity.json")
        assert ident["gate_sha256"]==gate_sha and ident["fit_tape_sha256"]==TAPE
        match=json.loads(reg)["matching"]
        assert (ident["development_ownership_sha256"],ident["initialization_sha256"])==(
            match["evaluation_ownership_sha256"],match["initialization_sha256"])
        assert ident["model_teacher_sha256"]=="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
        assert all(ident["device"][k]==v for k,v in gate["owner"]["gpu"].items())
        assert ident["method"]==gate["method"] and ident["coefficient"]==4
        latest=read("latest-run-status.json")
        completed=read(ARM+"/complete.json")
        ep=read(ARM+"/endpoint-0127.json")
        assert ep["arm"]==completed["arm"]==ARM and ep["step"]==127
        assert latest["arm"]==completed and completed["endpoints"]==[ep] and latest["historical_control_refits"]==0
        assert completed["applied_updates"]==127 and completed["owned_training_targets"]==32976
        assert completed["initialization_sha256"]==match["initialization_sha256"]
        steps=records(ARM+"/optimizer-steps.jsonl")
        ledger=records("budget.jsonl")
        assert len({a["segment"] for a in ledger})==1 and all(a["gate_sha256"]==gate_sha for a in ledger)
        start,end=ledger[0],ledger[-1]
        assert start["event"]=="launch" and end["event"]=="exit" and end["status"]==latest["status"]=="complete"
        assert end["attempted_updates"]==127 and end["evaluation_target_reserve"]==118080 and not end["exceeded_allocation"]
        fit_charges=[a for a in ledger if a["event"]=="update_attempt"]
        eval_charges=[a for a in ledger if a["event"]=="evaluation_attempt"]
        assert len(fit_charges)==127 and len(eval_charges)==28
        assert sum(a["expected_owned_targets"] for a in fit_charges)==32976
        for number,(charge,row) in enumerate(zip(fit_charges,steps,strict=True),1):
            assert charge["arm"]==ARM and charge["logical_step"]==charge["global_attempt"]==number and charge["expected_owned_targets"]==row["values"]["valid_targets"]
        for i,(charge,a) in enumerate(zip(eval_charges,ep["articles"],strict=True)):
            assert charge["doc_id"]==a["article_id"] and charge["owned_targets"]==a["per_article"]["valid_tokens"]
            assert charge["logical_step"]==127 and charge["arm"]==ARM
            assert read(f"{ARM}/dev-step-0127/article-{i:02}.json")==a
        observer=read("observer.json")
        assert observer["exit_code"]==0 and observer["job_active_processes_at_exit"]==0 and not observer["hard_timeout"]
        observed=(datetime.fromisoformat(observer["finished_utc"])-datetime.fromisoformat(observer["started_utc"])).total_seconds()
        outer=observer["elapsed_process_s"]
        assert abs(outer-observed)<.1 and 0<end["total_charged_s"]<=outer<=gate["limits"]["max_utility_wall_s"]
        assert observer["gate_sha256"]==gate_sha and latest["pid"]==start["pid"]
        groups,support=fit_reference(root)
        fit=fit_check(steps,groups)
        outcomes=comparisons(ep)
        report={"scientific_workload":fit,"observed_pair_digest":support,"article_statistics":outcomes,
            "archive_sha256":sha256(raw).hexdigest(),"archive_members":len(names),"delivery_members":len(delivery["payload"]),
            "fit_observed_pid":latest["pid"],"device":ident["device"], "remote_source":spec,
            "terminal_checkpoint_sha256":completed["checkpoint_sha256"],"terminal_student_tensors_sha256":completed["student_tensor_sha256"],
            "original_endpoint_sha256":sha256(find(ARM+"/endpoint-0127.json")).hexdigest(),
            "cost":{"outer_process_wall_s":outer,"native_budget_wall_s":end["total_charged_s"],
                    "recorded_invocation_s":latest["whole_invocation_wall_s"],"prior_wave_s":gate["limits"]["campaign_prior_gpu_s"],
                    "cumulative_wave_s":outer+gate["limits"]["campaign_prior_gpu_s"],
                    "post_exit_processes":observer["job_active_processes_at_exit"]}}
        return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("canonical_root",type=Path)
    p.add_argument("archive_ref")
    p.add_argument("outfile",type=Path)
    args=p.parse_args()
    out=check(args.canonical_root,args.archive_ref)
    args.outfile.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
