"""Validate every physically charged recovery step and every unique scientific tape index."""
import math

from native_fit import trace_identity
from native_journals import source_tape


def scientific(values):
    return {k:v for k,v in values.items() if k not in {"gpu_memory","synchronized_complete_step_wall_s"}}


def attempts(root, old_rows, new_rows, charges, final_rows=None):
    """Inputs are original 45 native rows, physical recovery journal and independent budget lines."""
    tape=source_tape(root)
    assert len(old_rows)==45 and [r["step"] for r in old_rows]==list(range(1,46))
    billed=[r for r in charges if r["event"]=="update_attempt"]
    assert len(billed)==len(new_rows)<=103
    cursor=32
    rebuilt=retained=skips=0
    represented=0
    skip_records=[]
    r46=[]
    compiled=list(old_rows)
    attempts_by_step={}
    prev_scale=65536.
    for physical,(r,fee) in enumerate(zip(new_rows,billed,strict=True),1):
        assert rebuilt + retained < 95 and skips < 8
        i=cursor+1
        attempts_by_step[i]=attempts_by_step.get(i,0)+1
        assert attempts_by_step[i]<=4
        cursor_fields = [r[k] for k in ("logical_cursor_before_attempt","source_checkpoint_step_before_attempt") if k in r]
        assert cursor_fields==[cursor] and r["logical_step"]==fee["logical_step"]==i
        assert r["recovery_global_attempt"]==fee["global_attempt"]==physical
        valid,keys=tape[i-1]
        v,d=r["values"],r["diagnostic"]
        assert fee["expected_owned_targets"]==r["native_physical_presentation_targets"]==v["valid_targets"]==valid
        assert r["use"]==("reconstruct_recorded_prefix" if i<=45 else "advance_retained_tape")
        represented+=valid
        trace_identity(v["relation"],keys)
        reconstructed=(.5*v["task_ce_sum"]+.5*v["kd_sum"])/valid+.10037147926393204*v["relation"]["raw_losses"]["relation"]
        assert abs(reconstructed-v["objective"])<1e-6
        assert d["semantic_call_count"]==1 and d["relation_receipt_present"] and d["teacher_detached"] and d["student_qkv_has_graph"]
        assert d["adam_step_counters_before"]==[cursor]*76 and d["amp_state_before"]["scale"]==v["scale_before"]==prev_scale
        prev_scale=d["amp_state_after"]["scale"]
        assert prev_scale==v["scale_after"]
        found_inf=any(v>0 for _,v in d["amp_found_inf"])
        if d["outcome"]=="amp_skip":
            assert i>45 and v["optimizer_applied"] is False and d["optimizer_step_calls"]==0
            assert found_inf and d["adam_step_counters_after"]==[cursor]*76
            assert prev_scale==d["amp_state_before"]["scale"]*d["amp_state_before"]["backoff_factor"]
            if i==46:
                assert d["model_sha256_before"]==d["model_sha256_after"] and d["adam_state_sha256_before"]==d["adam_state_sha256_after"]
                assert d["rng_restored_after_verified_skip"]
            skips+=1
            skip_records.append({"logical_step":i,"physical_attempt":physical,"owned":valid,
                                 "previous_scale":v["scale_before"],"new_scale":prev_scale,
                                 "nonfinite_params":d.get("scaled_inf_parameters")})
        else:
            assert d["outcome"]=="applied" and v["optimizer_applied"] is True and d["optimizer_step_calls"]==1
            assert not found_inf and d["adam_step_counters_after"]==[cursor+1]*76
            cursor+=1
            if cursor<=45:
                assert r["exact_recorded_scientific_trace_match"] and scientific(v)==scientific(old_rows[cursor-1]["values"])
                rebuilt+=1
            else:
                retained+=1
                compiled.append({"step":i,"values":v})
        if i==46:
            r46.append({"physical":physical,"outcome":d["outcome"],"model_before":d["model_sha256_before"],
                        "adam_before":d["adam_state_sha256_before"],"rng_before":d["rng_before"],
                        "model_after":d["model_sha256_after"],"adam_after":d["adam_state_sha256_after"]})
    for a,b in zip(r46,r46[1:]):
        assert a["outcome"]=="amp_skip" and b["model_before"]==a["model_after"] and b["adam_before"]==a["adam_after"]
        assert b["rng_before"]==a["rng_before"]
    if final_rows is not None:
        assert cursor==127 and rebuilt==13 and retained==82
        assert len(final_rows)==127 and final_rows[:45]==old_rows
        for a,b in zip(compiled[45:],final_rows[45:],strict=True):
            assert a["step"]==b["step"] and a["values"]==b["values"]
    return {"last_unique_logical_step":cursor,"total_unique_fit_owned":sum(n for n,_ in tape[:cursor]),
            "replayed_old_successful_steps":rebuilt,"new_scientific_applies":retained,
            "actual_recovery_attempts":len(new_rows),"actual_recovery_skips":skips,"skip_records":skip_records,
            "step46_model_and_adam_trace":r46,"physical_fit_attempts_all_invocations":46+len(new_rows),
            "physical_fit_target_presentations_all_invocations":11979+represented,
            "physical_optimizer_applications_both_invocations":45+rebuilt+retained}
