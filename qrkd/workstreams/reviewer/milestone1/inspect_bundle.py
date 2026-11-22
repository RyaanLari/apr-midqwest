"""Inspect compact source-bound JSON results without extracting archives or loading model code."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
def sha(data):
    return hashlib.sha256(data).hexdigest()
def require(ok, message):
    if not ok:
        raise ValueError(message)
def json_bytes(buf):
    def unique(entries):
        out={}
        for k,v in entries:
            require(k not in out,"duplicate JSON field")
            out[k]=v
        return out
    def nonfinite(name):raise ValueError("nonfinite JSON number")
    return json.loads(buf,object_pairs_hook=unique,parse_constant=nonfinite)
def near(a,b):return math.isclose(a,b,rel_tol=2e-12,abs_tol=2e-10)
def walk(obj):
    yield obj
    if isinstance(obj,dict):
        for v in obj.values():yield from walk(v)
    elif isinstance(obj,list):
        for v in obj:yield from walk(v)
def json_members(path,expected_sha):
    # The digest is taken from the separately pinned COMPLETE Git blob or coordinator accession.
    require(path.is_file(),"missing local bundle")
    with path.open("rb") as stream:got=hashlib.file_digest(stream,"sha256").hexdigest()
    require(got==expected_sha,"bundle SHA-256 mismatch")
    files={}
    if path.suffix.lower()==".json":
        require(path.stat().st_size<=64<<20,"compact JSON above inspection limit")
        files[path.name]=path.read_bytes()
    else:
        with ZipFile(path) as z:
            seen=set();total=0
            for obj in z.infolist():
                n=obj.filename;p=PurePosixPath(n)
                require(not p.is_absolute() and not any(c in (".","..") for c in p.parts) and "\\" not in n and ":" not in n and chr(0) not in n,"invalid archive path")
                require(n.casefold() not in seen,"duplicate archive member");seen.add(n.casefold())
                require(not stat.S_ISLNK(obj.external_attr>>16),"symbolic link in bundle")
                if obj.is_dir() or p.suffix.lower() not in (".json",".jsonl"):continue
                total+=obj.file_size
                require(obj.file_size<=64<<20 and total<=256<<20,"compact JSON above inspection limit")
                files[n]=z.read(obj)
    require(files,"no JSON reporting payload");return files
def summary(rows):
    require(len(rows)==4,"need four unique registered cells")
    require(len({v["gpu"] for v in rows.values()}) == 1, "cannot pair different devices")
    result=[]
    for seed in (104729,104759):
        kd=rows[seed,"ordinary_kd"];r=rows[seed,"trig_r1"]
        require(kd["init"]==r["init"],"different within-pair student initialization")
        require(kd["teacher"]==r["teacher"],"different within-pair frozen teacher")
        result.append({"seed":seed,"trig_minus_kd_nll":r["NLL"]-kd["NLL"],"kd_minus_trig_nll":kd["NLL"]-r["NLL"],"trig_minus_kd_ppl":r["PPL"]-kd["PPL"],"ppl_ratio_trig_over_kd":r["PPL"]/kd["PPL"],"wall_ratio_trig_over_kd":r["active_wall_s"]/kd["active_wall_s"]})
    return {"cells":[rows[k] for k in sorted(rows)],"paired":result,"mean_trig_minus_kd_nll":sum(r["trig_minus_kd_nll"] for r in result)/2,"scope":"two fixed development seeds, descriptive; positive trig minus KD NLL favors ordinary KD"}
def verify_native(record,identity,ref,backend=None,device="NVIDIA GeForce RTX 4080"):
    trial=record["trial"];seed=trial["seed"];family=trial["family"]
    require(type(seed) is int and str(seed) in ref["schedules"],"unexpected trial seed")
    if family=="dense_fidelity_r1":
        require(backend=="trig_r1","native dense family requires independently verified trig runtime binding")
        family="trig_r1"
    require(family in ("trig_r1","ordinary_kd"),"wrong family")
    slot,weight=(0,.025) if family=="trig_r1" else (3,0)
    require((trial["slot"],trial["temperature"],trial["beta"],trial["relation_coefficient"],trial["scale"])==(slot,2,.5,weight,1),"different frozen trial recipe")
    require(record["status"]=="complete" and record.get("error") is None,"job incomplete")
    require(identity["trial"]==trial and identity["job_id"]==record["job_id"],"setup and receipt refer to different jobs")
    require(device == identity["gpu"] and identity["device"]=="cuda","wrong training device")
    require(identity["fit_payload_sha256"]==ref["w2_train_payload"] and identity["development_payload_sha256"]==ref["w2_dev_payload"],"wrong source corpus")
    require(identity["teacher_tensor_sha256"]==ref["teacher_fp16_state_sha256"],"wrong frozen teacher")
    require(identity["parameters"]==30339456,"unexpected student shape")
    shape=identity["architecture"]
    require(tuple(shape[k] for k in ("n_embd","n_layer","n_head","vocab_size")) == (384,6,6,50257), "different native architecture")
    require(identity["source"]["revision"] == ref["teacher"]["revision"] and identity["source"]["tokenizer_sha256"] == ref["tokenizer_sha256"], "different teacher source or tokenizer")
    require(identity["tap"] == {"student":["ln_f",384],"teacher":["ln_f",768]}, "different feature taps")
    plan=ref["schedules"][str(seed)];owner=ref["development_owners_sha256"]
    require(record["schedule_sha256"]==identity["schedule_sha256"]==plan["tape_sha256"],"wrong training tape")
    require(record["steps"]==record["applied_updates"]==plan["logical_updates"] and record["owned_train_tokens"]==plan["training_targets"],"different update dose")
    dev=record["development"];require(dev["owned_key_sha256"]==identity["development_ownership_sha256"]==owner,"different scored targets")
    require(dev["valid_tokens"]==ref["development_targets"],"wrong development denominator")
    documents=dev["documents"];counts=ref["dev_document_token_counts"]
    require(len(documents)==len(counts) and {v["id"]:v["owned_targets"] for v in documents}==counts,"different document ownership")
    total=math.fsum(v["nll_sum"] for v in documents);nll=total/sum(counts.values())
    require(all(math.isfinite(v["nll_sum"]) and v["nll_sum"]>=0 for v in documents),"invalid document NLL")
    require(near(total,dev["total_nll"]) and near(nll,dev["mean_nll"]) and near(math.exp(nll),dev["perplexity"]),"inconsistent token-weighted NLL/PPL")
    require(math.isfinite(record["active_wall_s"]) and record["active_wall_s"]>0,"invalid measured wall")
    init=identity["initialization_sha256"];require(re.fullmatch(r"[0-9a-f]{64}",init) is not None,"missing initialization hash")
    return {"seed":seed,"method":family,"native_family":trial["family"],"gpu":identity["gpu"],"init":init,"matches_laptop_seed_init":init==ref["registered_model_inits"][str(seed)],"teacher":identity["teacher_tensor_sha256"],"train_tape":plan["tape_sha256"],"train_targets":plan["training_targets"],"updates":record["steps"],"dev_ownership":owner,"dev_targets":dev["valid_tokens"],"NLL":nll,"PPL":math.exp(nll),"active_wall_s":record["active_wall_s"]}

def inspect(path,complete,expected_sha):
    ref=json_bytes((HERE/"input_reference.json").read_bytes())
    done=json_bytes(complete.read_bytes())
    strings=[v for v in walk(done) if isinstance(v,str)]
    require(ref["experiment_id"] in strings,"COMPLETE has no registered experiment ID in this representation")
    require(expected_sha in strings,"COMPLETE does not bind the supplied bundle SHA")
    files=json_members(path,expected_sha)
    decoded={name:[json_bytes(line) for line in b.splitlines() if line] if name.lower().endswith(".jsonl") else json_bytes(b) for name,b in files.items()}
    receipts={};identity={}
    for name,z in decoded.items():
        for obj in walk(z):
            if not isinstance(obj,dict):continue
            if "identity" in obj and isinstance(obj["identity"],dict):
                obji=obj["identity"]
                if "job_id" in obji and "initialization_sha256" in obji:
                    job=obji["job_id"];require(job not in identity or identity[job]==obji,"conflicting setup identities");identity[job]=obji
            if all(k in obj for k in ["job_id","trial","development","applied_updates","status"]):
                job=obj["job_id"];require(job not in receipts or receipts[job]==obj,"conflicting terminal receipts");receipts[job]=obj
    require(receipts,"native terminal records unavailable in this representation; inspect the verified reporting schema")
    require(set(receipts)==set(identity),"native terminal/setup records incomplete")
    result={}
    for job,rec in receipts.items():
        row=verify_native(rec,identity[job],ref,None);key=(row["seed"],row["method"])
        require(key not in result,"duplicate logical trial");result[key]=row
    return {"experiment":ref["experiment_id"],"bundle":expected_sha,"complete_sha256":sha(complete.read_bytes()),"json_members":{k:sha(v) for k,v in files.items()},**summary(result)}
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("bundle",type=Path);parser.add_argument("complete",type=Path);parser.add_argument("--sha256",required=True)
    a=parser.parse_args()
    try:print(json.dumps(inspect(a.bundle,a.complete,a.sha256),indent=2))
    except (ValueError,KeyError,OSError) as exc:
        print(json.dumps({"status":"unverified","detail":str(exc)}));raise SystemExit(2)
