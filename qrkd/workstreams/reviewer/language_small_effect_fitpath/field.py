"""Validate the fitting-only projection against original sealed completions, then run the frozen estimator."""
import argparse
import gzip
import json
import math
from pathlib import Path

from custody import TAPE, inventory, digest, blob, load
from estimate import AUX, KD, estimate, require

AUDIT=("logical_step arm_attempt charged_attempt physical_job native_physical_segment owned_targets "
       "batch_sha256 reference_relation_sha256 pair_occurrences outcome optimizer_step_calls adam_step_before "
       "adam_step_after amp_found_inf grad_scale_before grad_scale_after candidate_raw_huber").split()
SCHEMA=["task_ce_sum","kd_sum_already_T_squared","native_logged_objective","owned_targets"]

def fingerprint(obj):
    return digest(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode())

def run(raw,expected):
    require(digest(raw)==expected,"Returned gzip digest differs")
    body=gzip.decompress(raw)
    pack=json.loads(body)
    seeds,originals,owners=inventory()
    ref=load(TAPE,"workstreams/tensor_networks/language_small_effect_roster/tape.json")["rows"]
    require(pack["study"]=="W2-SMALL-R1-C-FITPATH" and pack["schema"]==SCHEMA and pack["attempt_audit_schema"]==AUDIT,"Projection schema")
    require(len(pack["arms"])==22,"Expected exactly 22 journals")
    expected_keys=set(originals)
    physical={"first_job":[], "recovery":[]}
    cells={}; perarm={}; worst=0
    for a in pack["arms"]:
        seed,arm=a["seed"],a["arm"]
        key=(seed,arm)
        require(key not in cells and key in expected_keys and a["native_trace_sha256"]==originals[key]["journal_sha256"],"Unbound arm")
        rows,aud=a["records"],a["attempt_audit"]
        require(len(aud)==len(rows)==127 and fingerprint(rows)==a["applied_numerator_sha256"] and fingerprint(aud)==a["attempt_audit_sha256"],"Broken compact per-arm seal")
        errors=[]; edge_count=0; previous_scale=None
        for step,(num,record,registered) in enumerate(zip(rows,aud,ref,strict=True),1):
            a2=dict(zip(AUDIT,record,strict=True))
            phase=("first_job" if seed!=seeds[-1] or (arm==KD and step<=31) else "recovery")
            segment="recovery" if seed==seeds[-1] and arm==KD and step>31 else None
            require(a2["logical_step"]==a2["arm_attempt"]==a2["adam_step_after"]==step==a2["adam_step_before"]+1,"Step cursor")
            require(a2["outcome"]=="applied" and a2["optimizer_step_calls"]==1 and a2["amp_found_inf"] and all(v==0 for _,v in a2["amp_found_inf"]),"Verified native application")
            require(0<a2["grad_scale_before"]<=a2["grad_scale_after"] and (previous_scale is None or previous_scale==a2["grad_scale_before"]),"GradScaler transition")
            previous_scale=a2["grad_scale_after"]
            require(a2["physical_job"]==phase and a2["native_physical_segment"]==segment,"Unexpected physical execution")
            require(a2["owned_targets"]==num[3]==registered["owned_targets"] and a2["batch_sha256"]==registered["batch_sha256"] and a2["reference_relation_sha256"]==registered["relation_sha256"],"Wrong registered optimizer tape")
            require(a2["pair_occurrences"]==(registered["pair_occurrences"] if arm==AUX else 0),"Ordered relation occurrences")
            h=a2["candidate_raw_huber"]
            require((h is None) if arm==KD else isinstance(h,(float,int)) and h>=0 and math.isfinite(h),"Unexpected treatment feature")
            edge_count+=a2["pair_occurrences"]
            physical[phase].append((a2["charged_attempt"],num[3]))
            e=abs((num[0]+num[1])/(2*num[3])+.025*(h or 0.)-num[2])
            require(e<=3e-6,"Native objective mis-reconstructed")
            errors.append(e)
        require(edge_count==(507 if arm==AUX else 0),"Per-arm edge total")
        perarm[f"{seed}/{arm}"]={"raw_journal_sha256":a["native_trace_sha256"],"projected_rows_sha256":a["applied_numerator_sha256"],"attempt_metadata_sha256":a["attempt_audit_sha256"],"max_abs_objective_error":max(errors),"relation_occurrences":edge_count}
        cells[key]=rows
        worst=max(worst,max(errors))
    require(set(cells)==expected_keys,"Incomplete distinct arm roster")
    for job,attempts in physical.items():
        size=2571 if job=="first_job" else 223
        require(sorted(n for n,_ in attempts)==list(range(1,size+1)),"Missing/repeated physical precharge")
    out=estimate(seeds,cells,owners)
    return {"measurement":out,"integrity":{"applied_rows":sum(map(len,cells.values())),"distinct_job_charges":{k:len(v) for k,v in physical.items()},"charged_fit_presentations":{k:sum(t for _,t in v) for k,v in physical.items()},"max_abs_objective_error":worst,"total_relation_occurrences":sum(c["relation_occurrences"] for c in perarm.values()),"native_field_binding":perarm,"input_gzip_sha256":digest(raw),"input_json_sha256":digest(body)}}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("commit");ap.add_argument("path");ap.add_argument("sha256")
    args=ap.parse_args()
    result=run(blob(args.commit,args.path),args.sha256)
    result["source"]={"commit":args.commit,"path":args.path}
    Path(__file__).with_name("MEASUREMENTS.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
