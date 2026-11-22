"""Authenticate the native archive, peer-resident real logits oracle, process and paired arithmetic."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile
from field import actual_field


REMOTE="fcc8fc655d0d5d6f72278d11ef55b3ba245e56a2"
ROOT="handoff/language-minilm-v1/peer/w2-teacher-ref/"
def take(path):
    return subprocess.check_output(["git","show",REMOTE+":"+ROOT+path])
def h(x):return sha256(x).hexdigest()


def receive(artifacts):
    zb=take("device/native-analysis.zip"); inventory=json.loads(take("device/NATIVE-FILES.json"))
    terminal=json.loads(take("device/ENDPOINT-RETURN.json"))
    ab=take("audit/CPU2-WITNESSES.json"); audit=json.loads(ab)
    assert h(zb)==inventory["archive_sha256"]=="411f95b135d9702f0b0c902326339c169560cf9a70e07945a406aff8fbed4590"
    assert h(ab)==terminal["onsite_cpu2_receipt_sha256"]=="a3a6527a019891f670d1a2e129e5a3314d952b6f36b8f797c73c311abbbcd8ba"
    with ZipFile(BytesIO(zb)) as z:
        assert len(z.namelist())==34 and set(z.namelist())==set(inventory["members"]) and all(not k.endswith(".npy") for k in z.namelist())
        for k,v in inventory["members"].items():
            b=z.read(k);assert v=={"bytes":len(b),"sha256":h(b)}
        read=lambda n:z.read("W2-TEACHER-REF/"+n)
        rel=actual_field(read,artifacts)
        event=json.loads(read("result.json"))
        assert rel["result_sha256"]==inventory["terminal_native_sha256"]==terminal["native_terminal_sha256"]==audit["result_file_sha256"]
        witnesses=json.loads(read("witnesses.json"))["witnesses"]
        outer=json.loads(z.read("W2-TEACHER-REF-supervisor/observer.json"))
    assert terminal["exit_code"]==outer["exit_code"]==outer["job_active_processes_at_exit"]==terminal["remaining_processes"]==0
    assert outer["elapsed_process_s"]==terminal["outer_wall_s"]==inventory["outer_wall_s"]<outer["wall_cap_s"]==150
    assert not outer["hard_timeout"] and terminal["native_pid"]==event["pid"]==33908 and outer["logical_cpu"]==4
    assert audit["registered_stdlib_oracle_sha256"]=="8d8059a7c0904122ca398205c9d0b4990223775d4c812304bcf324a0289823c8"
    assert audit["raw_logits_transferred"] is False and audit["torch_imported"] is False and audit["tensor_model_calls"]==0
    assert audit["protected_payloads_opened"]==audit["accelerator_calls"]==0
    extracted=[]
    for a,w in zip(audit["independent_scalar_rows"],witnesses,strict=True):
        held=inventory["retained_witness_arrays_on_host"][w["npy_file"]]
        assert a["raw_bytes"]==100514==w["raw_bytes"] and held["bytes"]==a["npy_bytes"]==w["bytes"]==100642
        assert a["byte_sha256"]==w["raw_sha256"]==held["raw_sha256"] and a["npy_sha256"]==w["npy_sha256"]==held["npy_sha256"]
        assert a["target_id"]==w["target_token_id"] and a["target_logit"]==w["target_logit"] and a["same_scored_forward"] is True
        assert abs(a["log_z"]-w["logsumexp"])==a["log_z_abs_error"]<=1e-10 and abs(a["nll"]-w["nll"])==a["nll_abs_error"]<=1e-10
        extracted.append({"doc":a["document_id"],"position":a["target_offset"],"token":a["target_id"],"observed_dtype":a["observed_raw_dtype"],
             "token_nll":a["nll"],"independent_F64_error":a["nll_abs_error"],"independent_log_z_error":a["log_z_abs_error"],
             "npy_sha256":a["npy_sha256"],"raw_scalar_bytes_sha256":a["byte_sha256"]})
    rel.update({"return":REMOTE,"native_archive_sha256":h(zb)})
    resource={"return":REMOTE,"native_pid":event["pid"],"source_worker":"01a202ee-f9e2-7663-9053-63a3b187b9df",
        "native_device_worker":outer["owner"],"native_receipt_result_sha256":rel["result_sha256"],"verified_archive_member_count":34,
        "outer_wall_s":outer["elapsed_process_s"],"scoring_and_sidecar_wall_s":event["elapsed_scoring_and_receipts_s"],
        "started_utc":outer["started_utc"],"finished_utc":outer["finished_utc"],"host_peak_job_commit_bytes":outer["peak_job_committed_bytes"],
        "host_sampled_peak_working_set_bytes":outer["peak_job_tree_sampled_working_set_bytes"],"precision":"FP16 teacher/head SDPA, FP64 NLL, TF32 and autocast disabled",
        "raw_arrays_locally_opened":0,"raw_arrays_host_verified":3,"cpu2_witness_receipt_sha256":h(ab),"witnesses":extracted}
    return rel,resource


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("artifacts",type=Path);a.add_argument("--numeric",type=Path);a.add_argument("--resource",type=Path)
    args=a.parse_args();numeric,resource=receive(args.artifacts)
    for path,value in ((args.numeric,numeric),(args.resource,resource)):
        if path:
            with path.open("xb") as f:f.write((json.dumps(value,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(resource))
