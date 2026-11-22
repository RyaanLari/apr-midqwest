"""Audit true CPU8 identities, independent previous raw gradients and the four-ratio median."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

RETURN="be3c3b34bfd90121c2398ecb48a1357043f10746"
PEER="handoff/language-minilm-v1/peer/w2-l2-r1-pre/"
PREVIOUS="9132de1ceeae0126bd8c6ff72ab2de98d189e596:workstreams/reviewer/language_strength_match/cpu_results.json"
SOURCE="0c34281a47c8d5cb3e5b5825a86bf678baf2d95c:workstreams/reviewer/language_row_l2/PRELAUNCH_REVIEW.json"

def blob(ref):
    return subprocess.check_output(["git","show",ref])
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
def numerical(record, previous, cpu):
    old=previous["anchors"]
    assert record["initialization_sha256"]==previous["init_sha256"] and record["fit_tape_sha256"]==previous["fit_schedule"]
    assert record["model_updates"]==record["development_scores"]==0 and record["parameter_dtype"]=="float32"
    assert record["seed"]==209837
    rows=[]
    for i,(a,h) in enumerate(zip(record["anchors"],old,strict=True)):
        assert a["anchor_index"]==i and a["owned_targets"]==h["owned"] and a["scalars_finite"] and a["identity_verified"]
        assert all(v==0 for v in a["none_gradient_tensors"].values())
        norms=[a[k] for k in ("ordinary_l2","native_weighted_l2","row_l2_weighted_l2")]
        assert all(math.isfinite(n) and n>0 for n in norms)
        for j,k,tag in ((0,1,"ordinary_native"),(0,2,"ordinary_row_l2"),(1,2,"native_row_l2")):
            angle=a["dot_"+tag]/(norms[j]*norms[k])
            assert abs(angle-a["cosine_"+tag])<=1e-7 and abs(angle)<=1
        if cpu:
            pe=h["unique_parameter_grams_upper"]
            assert len(pe)==76
            b=math.sqrt(math.fsum(p[0] for p in pe.values()))
            n=.025*math.sqrt(math.fsum(p[3] for p in pe.values()))
            assert math.isclose(norms[0],b,rel_tol=.0001) and math.isclose(norms[1],n,rel_tol=.0001)
            assert abs(a["cosine_ordinary_native"]-h["cosines_ordinary_sparse__ordinary_covered__sparse_covered"][0])<1e-4
        weighted=(a["ce_sum"]+a["temperature_scaled_kl_sum"])/(2*a["owned_targets"])
        assert abs(weighted-a["ordinary_loss"])<1e-12
        ratio=norms[2]/norms[0]
        assert ratio==a["row_l2_to_ordinary"] and norms[1]/norms[0]==a["native_to_ordinary"] and len(a["windows"])==4
        for j,(m,t) in enumerate(zip(a["windows"],h["rows"],strict=True)):
            u=m["window"]
            assert (u["document_id"],u["start"],u["input_token_ids_sha256"],m["owned"])==(t["doc"],t["start"],t["input_sha256"],t["owned"])
            assert (j==0)==("relation" in m) and len(m["mask_sha256"])==64
            if j==0:
                plan=m["relation"]["shared_plan"]
                assert [k["offset"]-u["start"] for k in plan["keys"]]==t["positions"] and plan["pairs"]==t["edges"]
                assert [k["document_id"] for k in plan["keys"]]==[t["doc"]]*4
        rows.append({"anchor":i,"current_norms_base_native025_row025":norms,"prior_cpu_norms_base_native025":[b,n] if cpu else None,
                     "row_over_base":ratio,"native_over_base":norms[1]/norms[0],"signed_row_base_cosine":a["cosine_ordinary_row_l2"],
                     "signed_native_row_cosine":a["cosine_native_row_l2"],"owners":a["owned_targets"]})
    ratios=[r["row_over_base"] for r in rows]
    median=(sorted(ratios)[1]+sorted(ratios)[2])/2
    d=record["decision"]
    assert len(rows)==4 and sum(r["owners"] for r in rows)==1087 and d["fixed_coefficient"]==.025 and [d["lower"],d["upper"]]==[.01,.1]
    assert d["four_row_l2_to_base_ratios"]==ratios and d["median_row_l2_to_base"]==median and d["inside_registered_band"] is (.01<=median<=.1)
    return rows,median

def run():
    prefix=RETURN+":"+PEER
    fetch=lambda p:json.loads(blob(prefix+p))
    audited=json.loads(blob(SOURCE))
    o,ex,pr,inp,d=[fetch(n) for n in ("outer.json","EXECUTION.json","PROCESS.json","native/inputs.json","native/calibration.json")]
    assert o==ex["process"] and o["exit_code"]==o["active_at_exit"]==0 and o["termination_reason"] is None
    assert ex["release"]==pr["release"] and ex["native_owner"]==pr["operator"] and pr["bound_argv_observed"]
    assert o["affinity_cpu"]==8 and inp["cpu_affinity"]==pr["affinity"]==[8] and o["observed_processes"][str(pr["native_pid"])]["affinity"]==[8]
    assert set(o["numerical_thread_environment"].values())=={"1"}
    assert 0<o["outer_wall_s"]<o["wall_max_s"]==900 and all(0<o[k]<o["memory_exclusive_bound_bytes"]==int(5.5*2**30) for k in ["peak_job_committed_bytes","sampled_peak_job_tree_working_set_bytes"])
    files={}
    for name,v in ex["files"].items():
        raw=blob(prefix+"native/"+name)
        assert len(raw)==v["bytes"] and sha(raw)==v["sha256"]
        files[name]=sha(raw)
    for name,ref in ex["source_files"].items():
        raw=blob(ref["source"])
        assert sha(raw)==ref["sha256"] and ref["bytes"]==len(raw)
    assert inp["objective_lf_sha256"]==audited["source_sha256"]["objective.py"] and inp["probe_lf_sha256"]==audited["source_sha256"]["probe.py"]
    assert all(sha(blob(inp["native_commit"]+":"+n))==v for n,v in inp["verified_native_sources"].items())
    assert [inp["development_payloads_opened"],inp["seed"],inp["owned"],inp["fit_documents"]]==[0,209837,32976,256]
    assert inp["schedule_sha256"]==d["fit_tape_sha256"] and d["device"]=="cpu" and d["isolated_numerical_scale"]==1 and d["teacher_dtype"]=="torch.float32"
    assert d["teacher_tensor_sha256"]=="60cf43970898870a23f76aaf30123b578c8deb012f8ba74cab5848eabdb080f2"
    for i,(a,q) in enumerate(zip(d["anchors"],inp["anchors"],strict=True)):
        assert fetch(f"native/anchor-{i:02d}.json")==a and q["roster_sha256"]==a["roster_sha256"]
        for u,v in zip(a["windows"],q["rows"],strict=True):
            assert all(v[k]==val for k,val in u["window"].items()) and u["owned"]==v["owned"]
    rows,median=numerical(d,json.loads(blob(PREVIOUS)),True)
    return {"target":"W2-L2-R1 CPU8 measured admission","decision":"accepted_cpu_row_l2_eligibility" if .01<=median<=.1 else "accepted_cpu_ineligible",
            "type":"independent_fitting_only_cpu_field_review","reviewer":"01a20188-c71a-7c51-9938-ddccdca93cd0","producer":ex["native_owner"],
            "native_commit":RETURN,"native_directory":PEER,"exclusive_prior_source_review":SOURCE,"source_sha256":audited["source_sha256"],
            "calibration_sha256":files["calibration.json"],"input_sha256":files["inputs.json"],"native_files":files,
            "process_sha256":sha(blob(prefix+"PROCESS.json")),"outer_sha256":sha(blob(prefix+"outer.json")),
            "pid":pr["native_pid"],"outer_wall_seconds":o["outer_wall_s"],"gradient_window_wall_seconds":d["wall_seconds"],
            "whole_job_peak_committed_bytes":o["peak_job_committed_bytes"],"sampled_tree_peak_working_set_bytes":o["sampled_peak_job_tree_working_set_bytes"],
            "anchors":rows,"median_ratio":median,"band":[.01,.1],"independent_comparator":PREVIOUS,
            "scope":"Full-parameter norm direction and numerical admission on four four-window batches of one fitting article. All ordinary and original weighted native norms checked against separately aggregated 76-tensor gradients; row-L2 full-model norms checked from returned scalars plus a separate raw-coordinate gradient fixture. GPU admission and post-training quality require their own observations.",
            "logical_cores":[8],"optimizer_steps":0,"development_scores":0}

if __name__=="__main__":
    Path(sys.argv[1]).write_bytes((json.dumps(run(),indent=2,allow_nan=False)+"\n").encode())
