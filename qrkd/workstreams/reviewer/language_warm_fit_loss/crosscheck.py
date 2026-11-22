"""Compare the independent three-journal reduction with the sealed producer's numbers."""
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("reviewer_warm_component_audit",HERE/"audit.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
git,sha,OLD,NEW,read_fields,SIG,NATIVE,REG=(getattr(audit,k) for k in ("git","sha","OLD","NEW","read_fields","SIG","NATIVE","REG"))
FIELD={"CE":"gold_task_ce_per_owned","T2_KL":"T_squared_KL_per_owned","base":"native_base_per_owned"}
def compare(ref):
    pbytes=git(ref+":workstreams/classical_baselines/language_warm_fit_loss/result.json")
    p=json.loads(pbytes)
    xbytes=(HERE/"result.json").read_bytes(); x=json.loads(xbytes)
    assert p["protocol"]==REG.split(":")[0] and p["development_scores_read"]==p["local_model_calls"]==0
    err=[]; signs=0; pairs=0; nrows=0
    def numeric(a,b):
        err.append(abs(a-b))
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=5e-14),(a,b)
    real={}
    for key,name in zip(SIG,NATIVE):
        real[key],summary=read_fields(name,key,NEW if key=="broken" else OLD)
        measured=p["physical_accounting"][key]
        assert measured["precharges"]==measured["applied_updates"]==summary["applied"]==127 and measured["physical_target_presentations"]==summary["physical_target_presentations"]==32779
        matches=[v for f,v in p["immutable_input_files"].items() if f.endswith("/"+name+"/fit-attempts.jsonl")]
        assert len(matches)==1 and matches[0]["sha256"]==summary["journal_sha256"]
        assert len(real[key])==127
        nrows+=len(real[key])
        for field,orig in FIELD.items():
            row=real[key][128]; numeric(row[field]/row["n"],p["common_first_B4"]["metrics"][key][orig])
            row=real[key][164]; numeric(row[field]/row["n"],p["empty_164_all_arms"][key]["measured_per_owned"][orig])
    for block,entry in p["intervals"].items():
        lo,hi=entry["first_step"],entry["last_step"]
        matched=x["periods"][f"{lo}-{hi}"]
        for a,rows in entry["arms"].items():
            v=matched["arms"][a]
            for f,orig in FIELD.items():numeric(v[f],rows["preupdate"][orig])
            assert v["occurrences"]==rows["ordered_aux_occurrences"] and v["distinct_within_step_edges"]==rows["within_step_unique_aux_pairs"]
            assert v["active_steps"]==rows["aux_active_steps"] and rows["owned"]==matched["owners"]
            if v["active_steps"]:numeric(v["mean_Huber_among_supported"],rows["mean_raw_huber_over_active_steps"])
        for k,items in entry["contrasts"].items():
            assert items["owned"]==matched["owners"] and items["total_steps"]==matched["steps"]
            for f,orig in FIELD.items():
                m=matched["contrasts"][k][f];numeric(m["delta_per_owner"],items["token_weighted_delta"][orig])
                assert (m["smaller_steps"],m["larger_steps"],m["equal_steps"])==tuple(items["per_step_sign_counts"][orig][v] for v in ("lower","higher","equal"))
                signs+=1
    for name,tr in p["stepwise_contrasts"].items():
        a,b=name.split("_minus_")
        for event in tr:
            i=event["step"];den=event["valid_targets"]
            for f,orig in FIELD.items():
                e=(real[a][i][f]-real[b][i][f])/den
                numeric(e,event["delta_owned"][orig])
                assert event["delta_signs"][orig]==("higher" if e>0 else "lower" if e<0 else "equal")
                pairs+=1
    assert (nrows,signs,pairs)==(381,45,1143)
    assert p["ownership"]["overlapping_owned_keys"]==0 and p["ownership"]["full_254_owned_unique"]==65755
    return dict(producer=ref,producer_result_sha256=sha(pbytes),reviewer_original_result_sha256=sha(xbytes),exact_source_rows=nrows,
        individual_paired_step_and_component_signs=pairs,matched_block_contrast_sign_tallies=signs,
        scalar_numerical_checks=len(err),maximum_absolute_difference=max(err),new_model_evaluations=0,new_optimizer_steps=0)

if __name__=="__main__":
    Path(sys.argv[2]).write_bytes((json.dumps(compare(sys.argv[1]),indent=2)+"\n").encode())
