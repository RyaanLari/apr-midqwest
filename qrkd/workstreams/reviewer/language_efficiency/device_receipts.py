"""Read EFF-LM-01 local/returned JSON as data and independently reconstruct the workload and cost."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
from tokenizers import Tokenizer
from cpu_costs import paired

HERE=Path(__file__).resolve().parent
NATIVE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
INPUT="cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
RUNNER="e0f2957dc847d9b10eeb2c86073eb4d837e24383"
FOLDER="workstreams/experiments/language_efficiency/"
FAMILY=["ordinary_kd","dense_r1","trig_r1","dense_r2","analytic_r2"]
MATCH=[("dense_r1","trig_r1"),("dense_r2","analytic_r2")]
EDGES=[[0,1],[1,2],[0,1],[2,3]]
SELECT=["published_first_row_4_pairs","representative_B4_all_rows_16_pairs"]


def h(x):
    return hashlib.sha256(x).hexdigest()


def blob(ref,path):
    return subprocess.check_output(["git","show",ref+":"+path])


def pack_hash(v):
    return h(json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode())


def ordered_windows(root,source):
    bundle=blob(INPUT,"handoff/wiki4080/inputs.zip")
    with ZipFile(io.BytesIO(bundle)) as z:
        path="proto001-wikitext-articles-v2/wikitext2.train.jsonl"
        row=next(r for r in map(json.loads,z.read(path).splitlines()) if r["document_id"]=="wikitext2:train:row22064")
    tok_bytes=(root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json").read_bytes()
    assert h(tok_bytes)==source["tokenizer_sha256"]
    tokens=Tokenizer.from_str(tok_bytes.decode()).encode(row["text"],add_special_tokens=False).ids
    windows=[];keys=[];pairs=[]
    for i in range(4):
        start=64*i
        end=start+128
        first=1 if i==0 else start+64
        windows.append({"epoch":0,"document_id":row["document_id"],"start":start,"end":end,"first_owned":first,
                        "input_token_ids_sha256":pack_hash(tokens[start:end])})
        offsets=[1,42,85,126] if i==0 else [start+63,start+84,start+105,start+126]
        for ofs in offsets:
            keys.append({"sample_id":f"0/{row['document_id']}/{start}-{end}","document_id":row["document_id"],"offset":ofs,"token_id":tokens[ofs]})
        pairs.extend([[4*i+a,4*i+b] for a,b in EDGES])
    return windows,keys,pairs


def timed(row):
    assert row["wall_s"]>0 and row["gpu_event_ms"]>0
    for k in ("allocated","reserved"):
        before,end,peak,delta=[row[n][k] for n in ("memory_baseline_bytes","memory_end_bytes","memory_peak_bytes","memory_peak_delta_bytes")]
        assert peak>=max(before,end)>=0 and delta==peak-before
    assert row["memory_peak_bytes"]["reserved"]>=row["memory_peak_bytes"]["allocated"]


def timing(rows,baseline,candidate,field,scale=1):
    left,right=rows[baseline],rows[candidate]
    return paired([r[field]*scale/r.get("iterations",1) for r in left],[r[field]*scale/r.get("iterations",1) for r in right])


def clocks(left,right,rows):
    result={"wall_ms":timing(rows,left,right,"wall_s",1000),"cuda_event_ms":timing(rows,left,right,"gpu_event_ms")}
    for key in ("memory_baseline_bytes","memory_end_bytes","memory_peak_bytes","memory_peak_delta_bytes"):
        result[key]={name:[r[key] for r in rows[name]] for name in (left,right)}
    return result


def audit(directory,root):
    raw=(directory/"result.json").read_bytes()
    rec=json.loads(raw)
    events=[json.loads(line) for line in (directory/"events.jsonl").read_bytes().splitlines()]
    env=json.loads((directory/"environment.json").read_bytes())
    expected_native_sha=h(raw)
    envelope=directory/"RETURN.json"
    if envelope.is_file():
        # Scientific data are reserialized after the peer redacts host paths, UUIDs and PCI IDs.
        evidence=json.loads(envelope.read_bytes())
        assert envelope.read_bytes()==blob("29976288efd759ce41a4da60123a2b53f6d04ef7","handoff/language-efficiency-v1/peer/RETURN.json")
        for filename,meta in evidence["files"].items():
            assert filename in ("result.json","events.jsonl","environment.json") and meta["available"]
            data=(directory/filename).read_bytes()
            assert meta["published_copy"]=={"bytes":len(data),"sha256":h(data)}
        assert set(evidence["files"])=={"result.json","events.jsonl","environment.json"}
        assert evidence["native_pid"]==rec["pid"] and evidence["status"]=="complete" and evidence["exit_code"]==rec["exit_code"]==0
        expected_native_sha=evidence["files"]["result.json"]["local_original"]["sha256"]
    assert events[-1]["result_sha256"]==expected_native_sha and events[-1]["exit_code"]==rec["exit_code"]
    assert rec["runner_sha256"]==h(blob(RUNNER,FOLDER+"benchmark.py"))
    assert env==rec["runtime"] and env["deterministic_algorithms"] and not env["tf32_matmul"] and not env["tf32_cudnn"]
    assert rec["exit_code"]==0 and rec["status"]=="complete" and rec["physical_shots"]==rec["new_training_trajectories"]==rec["development_scores"]==0
    refs=json.loads((HERE.parent/"milestone1/input_reference.json").read_bytes())
    source=rec["provenance"]
    assert source["base_commit"]==NATIVE and source["input_commit"]==INPUT and source["fit_only_modeling"]
    for path,expected in source["native_sha256_lf"].items():
        assert h(blob(NATIVE,path).replace(bytes([13,10]),bytes([10])))==expected
    ready=json.loads(blob(INPUT,"handoff/wiki4080/INPUTS-READY.json"))
    assert source["input_members"]=={r["path"]:{"size":r["size"],"sha256":r["sha256"]} for r in ready["members"]}
    windows,keys,allpairs=ordered_windows(root,refs)
    batch=rec["batch"]
    assert windows==batch["scheduled_windows"] and batch["owned_targets"]==sum(w["end"]-w["first_owned"] for w in windows)==319
    assert batch["seed"]==104729 and batch["initialization_sha256"]==refs["registered_model_inits"]["104729"] and batch["tape_sha256"]==refs["schedules"]["104729"]["tape_sha256"]
    assert batch["fit_payload_sha256"]==refs["w2_train_payload"]
    for name,tr in batch["trials"].items():
        assert tr["temperature"]==2 and tr["beta"]==.5 and tr["scale"]==1 and tr["relation_coefficient"]==(0 if name=="ordinary_kd" else .025)
    captured=blob(RUNNER,FOLDER+"fit_hidden.npz")
    assert h(captured)==source["m1_fixture_sha256"]
    with np.load(io.BytesIO(captured),allow_pickle=False) as x:
        frozen={k:h(np.ascontiguousarray(x[k]).tobytes()) for k in ("student","teacher")}
    assert set(rec["panels"])==set(SELECT)
    for i,name in enumerate(SELECT):
        n=(4,16)[i]
        panel=rec["panels"][name]
        assert panel["keys"]==keys[:n] and panel["pairs"]==allpairs[:n] and panel["student_raw_shape"]==[n,384] and panel["teacher_raw_shape"]==[n,768]
        if i==0:
            assert all(panel[k+"_sha256"]==v for k,v in frozen.items())
    parity=rec["kernel_parity"]
    assert len(parity)==8 and len({(x["panel"],x["dtype"],x["dense"],x["alternate"]) for x in parity})==8
    for q in parity:
        val,grad=(1e-11,1e-11) if q["dtype"]=="float64" else (3e-6,3e-7)
        assert q["panel"] in SELECT and (q["dense"],q["alternate"]) in MATCH and (val,grad)==(q["value_tolerance"],q["raw_gradient_tolerance"])
        assert max(q["max_abs_student_value"],q["max_abs_teacher_value"],q["weighted_huber_abs"])<=val
        assert max(q["max_abs_signed_raw_student_vjp"],q["max_abs_weighted_huber_raw_student_vjp"])<=grad
        assert min(q["max_dense_raw_signed_gradient"],q["max_dense_raw_weighted_huber_gradient"])>0
    out={"raw_sha256":h(raw),"mode":rec["mode"],"runner_sha256":rec["runner_sha256"],"native":NATIVE,"physical_tape":batch["tape_sha256"],
         "owned_targets":319,"parity":parity,"device":env["gpu"],"invocation_wall_s":rec["invocation_wall_s"],"micro":[],"macro":[]}
    if rec["mode"]=="cpu-dry":
        assert rec["attempted_optimizer_updates"]==rec["applied_optimizer_updates"]==0 and not rec["kernel_timings"] and not rec["optimizer_steps"]
        return out
    assert rec["mode"]=="gpu" and batch["teacher_tensor_sha256"]==refs["teacher_fp16_state_sha256"]
    assert env["gpu"]["selected"]["name"]==env["gpu"]["cuda_name"] and batch["teacher_dtype"]=="torch.float16" and batch["student_dtype"]=="torch.float32"
    process=rec["kernel_timings"]
    assert len(process)==48
    for name in SELECT:
        for left,right in MATCH:
            by={}
            for mode in (left,right):
                a=sorted([r for r in process if r["mode"]==mode and r["panel"]==name],key=lambda r:r["block"])
                assert [r["block"] for r in a]==list(range(6))
                for k,r in enumerate(a):
                    assert r["iterations"]==16 and r["dtype"]=="float32" and r["position"]==((k%2) if mode==left else 1-k%2)
                    timed(r)
                by[mode]=a
            out["micro"].append({"panel":name,"dense":left,"candidate":right,**clocks(left,right,by)})
    steps=rec["optimizer_steps"]
    assert rec["attempted_optimizer_updates"]==rec["applied_optimizer_updates"]==len(steps)==15
    assert [r["mode"] for r in steps]==FAMILY*2+FAMILY[::-1]
    e_done=[{k:v for k,v in e.items() if k not in ("event","utc")} for e in events if e["event"]=="step_done"]
    assert e_done==steps
    max_objective_error=0
    for cell in steps:
        timed(cell)
        assert cell["initialization_sha256"]==batch["initialization_sha256"] and cell["tape_sha256"]==batch["tape_sha256"] and cell["dropout_seed"]==batch["dropout_seed"]
        res=cell["result"]; mode=cell["mode"]
        assert cell["warmup"]==(cell["repeat"]==0) and res["optimizer_applied"] and res["valid_targets"]==319
        assert cell["parameter_witness_grad_l2"]>0 and cell["parameter_witness_max_abs_update"]>0
        c=res["relation"]
        if mode=="ordinary_kd":
            assert c is None and not cell["route_calls"]
            rel=0
        else:
            assert c["keys"]==keys[:4] and c["pairs"]==EDGES
            assert [v["role"] for v in cell["route_calls"]]==["student","teacher"] and all(x["actual_backend"]==mode and x["pairs"]==4 for x in cell["route_calls"])
            rel=c["raw_losses"]["relation"]
            assert rel>0
        objective=.5*(res["task_ce_sum"]+res["kd_sum"])/319+.025*rel
        err=abs(objective-res["objective"])
        max_objective_error=max(max_objective_error,err)
        assert err<3e-6
    for row in rec["step_parity"]:
        left,right=row["dense"],row["alternate"]
        subset={x["mode"]:x for x in steps if x["repeat"]==row["repeat"]}
        assert (left,right) in MATCH and abs(subset[left]["result"]["objective"]-subset[right]["result"]["objective"])==row["objective_error"]<=2e-5
        assert row["parameter_witness_max_abs_difference"]<=2e-5
    for left,right in MATCH:
        by={mode:sorted([r for r in steps if r["mode"]==mode and not r["warmup"]],key=lambda r:r["repeat"]) for mode in (left,right)}
        assert all([r["repeat"] for r in ordered]==[1,2] for ordered in by.values())
        out["macro"].append({"dense":left,"candidate":right,**clocks(left,right,by)})
    out["verified_steps"]=len(steps)
    out["step_parity"]=rec["step_parity"]
    out["independent_objective_max_error"]=max_objective_error
    out["baseline_ordinary_steps"]=[{k:v for k,v in s.items() if k.startswith("memory_") or k in ("wall_s","gpu_event_ms","repeat")} for s in steps if s["mode"]=="ordinary_kd" and not s["warmup"]]
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("canonical_root",type=Path)
    a=parser.parse_args()
    print(json.dumps(audit(a.directory,a.canonical_root),indent=2))
