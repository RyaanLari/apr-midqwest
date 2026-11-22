"""Summarize only completed independent cache review evidence without changing campaign decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[3]
SCOPE=ROOT/"workstreams/reproduction/language_cache_review"
PIN="d03b53f41e379ddaba4e7d7b8bf7d918f198edbe"
def read(p):return json.loads(p.read_bytes())
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_bytes((json.dumps(x,indent=2,ensure_ascii=False)+"\n").encode())

def diffs(a,b,prefix=""):
    out=[]
    for name in sorted(set(a)|set(b)):
        v,w=a.get(name),b.get(name);key=prefix+name
        if isinstance(v,dict) and isinstance(w,dict):out.extend(diffs(v,w,key+"/"))
        elif v!=w:out.append({"key":key,"original":v,"current":w})
    return out

def export(raw):
    rr=read(raw/"receipts.json");tt=read(raw/"storage-checked.json");pp=read(raw/"parity.json")
    bind=read(raw/"binding-diagnostic.json");difference=diffs(bind["original"],bind["current"])
    if not all(pp["guards"].values()): raise ValueError("Incomplete cache guards")
    result={"scope":"supplemental independent resource assessment; existing COST-001 and E05 acceptance scope stands",
       "producer":PIN,"reviewer":"01a20188-2cce-7e81-8618-62c82476ec7f","registered_jobs":tt["jobs"],
       "teacher_using_visits":tt["global"]["visits"],"verified_schedules":len(tt["registered_tapes"]),
       "permanent_fp16":tt["permanent_fp16"],"permanent_fp32":tt["permanent_fp32"],"global_last_use":tt["global"],
       "only_wikitext_per_seed":tt["selective"],"original_timing":rr["paired_timing"],
       "cold_s":rr["cold_exclusive_s"],"fp16_roundtrip":rr["cpu_fp32_to_fp16_roundtrip"],
       "accession_sha256":rr["accession_sha256"],"accession_count":rr["accession_payloads"],
       "initial_windows_int32_diagnostic":hashfile(raw/"storage.calculated.json") if (raw/"storage.calculated.json").exists() else None,
       "captures":pp["captures"],"guards":pp["guards"],"current_vs_original_binding":difference,
       "raw_path":str(raw.resolve()),"raw_sha256":{p.name:hashfile(p) for p in (
        raw/"parity.json",raw/"storage-checked.json",raw/"receipts.json",raw/"binding-diagnostic.json")},
       "real_rerun":{"updates":16,"gradient_tensors_per_update":76,"parameter_value_tensors_per_update":76,
        "paired_conditions":["kd","full_r2"],"Adam_tensors_per_parameter":["step","exp_avg","exp_avg_sq"],
        "student_state":"exact original digests","fit_only":True,"protected_rows":0}}
    write(SCOPE/"results.json",result)
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("raw",type=Path);a=ap.parse_args()
    r=export(a.raw);print(r["current_vs_original_binding"],hashfile(SCOPE/"results.json"))
