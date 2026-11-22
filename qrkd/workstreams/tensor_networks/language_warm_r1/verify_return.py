"""Recompute the frozen decision and cross-check returned CPU measurements against all eight layer blocks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
PIN="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
STUDENT="d96ffdae1e4da1803ec30c8a179c94cc31029419b05793408224056426b21e20"


def close(x,y,*,abs_tol=1e-13,rel_tol=2e-10):
    assert math.isfinite(x) and math.isfinite(y) and math.isclose(x,y,rel_tol=rel_tol,abs_tol=abs_tol),(x,y)


def verify(folder,outer_file):
    def read(p):
        return json.loads(p.read_bytes())
    data=read(folder/"result.json");state=read(folder/"checkpoint-identity.json")
    tape=read(folder/"tape.json");source_tape=read(HERE/"fit_tape/tape.json");outer=read(outer_file)
    assert outer["wall_max_s"]==900 and outer["memory_exclusive_bound_bytes"]==5905580032 and 0<outer["hard_job_commit_limit_bytes"]<5905580032
    assert outer["affinity_cpu"]==0 and outer["exit_code"]==0 and outer["termination_reason"] is None and outer["active_at_exit"]==0
    assert outer["peak_job_committed_bytes"]<=outer["hard_job_commit_limit_bytes"] and outer["sampled_peak_job_tree_working_set_bytes"]<5905580032
    assert 0<outer["outer_wall_s"]<=900 and outer["enforced_job_flags"]&0x2210==0x2210
    assert all(str(v)=="1" for v in outer["numerical_thread_environment"].values())
    assert (state["step"],state["owned"],state["state_slot_count"],state["step_counter_range"],state["archive_bytes"])==(127,32976,76,[127,127],364172123)
    assert state["student_tensor_sha256"]==STUDENT and state["archive_sha256"]==data["source_checkpoint_sha256_after"]==PIN
    assert state["cpu_rng_restored_for_replay"] and state["cuda_rng_digest_only"] and state["historical_AMP_scaler"]["scale"]==65536.
    assert len(state["saved_RNG"]["cpu_rng"]["sha256"])==len(state["saved_RNG"]["cuda_rng"]["sha256"])==64
    assert not state["cuda_initialized"] and not data["cuda_initialized"] and data["real_optimizer_steps"]==data["development_scores"]==0
    for key in ("full_tape","prefix_sha256","suffix_sha256","subset_sha256","rows","owned","batch_sha256"):
        assert tape[key]==source_tape[key],key
    ratio=[];cosine=[];delta=[]
    assert len(data["anchors"])==4 and data["device"]=="cpu" and data["cpu_affinity"]==[0]
    for i,row in enumerate(data["anchors"]):
        assert read(folder/f"anchor-{128+i}.json")==row
        assert (row["anchor_index"],row["scientific_step"],row["frozen_model_step"],row["batch_sha256"])==(127+i,128+i,127,tape["batch_sha256"][i])
        assert row["owned_B4"]==tape["owned"][i]==sum(row["owned_B1"])
        assert row["first_window_pairs"]==[[0,1],[1,2],[0,1],[2,3]]
        assert len(row["first_window_keys"])==4
        win=tape["rows"][i][0]
        assert [(k["document_id"],k["offset"]) for k in row["first_window_keys"]]==[(win["document_id"],win["start"]+p) for p in (63,84,105,126)]
        assert len(row["layers"])==8
        blocks=list(row["layers"].values())
        b2=math.fsum(g["ordinary_l2"]**2 for g in blocks)
        r2=math.fsum(g["relation_lambda4_l2"]**2 for g in blocks)
        signed=math.fsum(g["dot"] for g in blocks)
        current_ratio=math.sqrt(r2/b2); current_cosine=signed/math.sqrt(b2*r2)
        for key,v in (("ordinary_l2",math.sqrt(b2)),("relation_lambda4_l2",math.sqrt(r2)),("dot",signed),
                      ("signed_cosine",current_cosine),("relation_to_ordinary",current_ratio)):
            close(v,row["full"][key])
        ratio.append(current_ratio);cosine.append(current_cosine)
        a=row["simulated_AdamW_step_128"]
        b,t=a["ordinary_step_l2"],a["combined_step_l2"]
        residual=b*b+t*t-2*b*t*a["signed_cosine_between_steps"]
        close(residual,a["step_difference_l2"]**2,abs_tol=3e-12*max(b*b,t*t,1.e-20))
        close(a["step_difference_l2"]/b,a["relative_difference"])
        delta.append(a["relative_difference"])
    mid=median(ratio);npos=sum(c>0 for c in cosine)
    decision="eligible_for_separate_paired_suffix_ticket" if .01<=mid<=.10 and npos>=3 else "stop_at_fitting_only"
    assert decision==data["eligibility"]["decision"] and npos==data["eligibility"]["positive_cosines"]
    close(mid,data["eligibility"]["median_ratio"])
    paths=sorted(folder.glob("*.json"))+[outer_file]
    return {"decision":decision,"full_ratios":ratio,"cosines":cosine,"median_ratio":mid,"positive":npos,
            "simulated_AdamW_update_relative_difference":delta,
            "observer":{"peak_RSS":outer["sampled_peak_job_tree_working_set_bytes"],"peak_committed":outer["peak_job_committed_bytes"],
                        "wall_s":outer["outer_wall_s"],"exit":outer["exit_code"],"cpu":outer["affinity_cpu"]},
            "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("outer",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    assert not a.output.exists()
    a.output.write_bytes((json.dumps(verify(a.folder,a.outer),indent=2)+"\n").encode())
