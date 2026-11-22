"""Check the native MiniLM calibration and original applied updates against the W2 fit tape."""
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"language_efficiency"))
from native_journals import source_tape


def trace_identity(relation, keys):
    assert relation["keys"]==keys
    pairs=[[a,b] for a,b in ((0,1),(1,2),(0,1),(2,3)) if b<len(keys)]
    queries=[max(p) for p in pairs]
    assert relation["pairs"]==pairs and relation["query_occurrences"]==queries
    assert relation["routes"]==["QQ","KK","VV"] and relation["common_relation_heads"]==12
    assert relation["tap"]=="transformer.h[-1].attn.c_attn"
    s,t=relation["student_qkv_shape"],relation["teacher_qkv_shape"]
    assert s[:2]==t[:2] and s[0]==1 and s[2]==1152 and t[2]==2304
    return queries


def audit(root, gate, calibration, rows, *, prefix=None):
    tape=source_tape(root)
    assert len(tape)==127 and len(calibration["anchors"])==4
    if prefix is not None:
        assert 1 <= prefix < 127
        tape = tape[:prefix]
    assert len(rows)==len(tape)
    assert calibration["optimizer_updates"]==calibration["development_scored"]==0
    assert calibration["init_sha256"]=="d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
    norms=[]
    for i,anchor in enumerate(calibration["anchors"],1):
        assert anchor["batch_one_based"]==i
        valid,keys=tape[i-1]
        assert anchor["actual_owned_fit_targets"]==valid and anchor["native_dropout"]==0
        assert trace_identity(anchor["relation_identity"],keys)==[1,2,1,3]
        qr,mi=anchor["weighted_r1_grad_l2"],anchor["raw_minilm_grad_l2"]
        assert math.isfinite(qr) and math.isfinite(mi) and min(qr,mi)>0
        norms.append([qr,mi])
    coeff=math.hypot(*(r[0] for r in norms))/math.hypot(*(r[1] for r in norms))
    assert math.isclose(coeff,calibration["coefficient"],rel_tol=1e-12)
    assert abs(calibration["achieved_joint_weighted_minilm_to_r1_ratio"]-1)<1e-12
    counts=Counter()
    errors=[]
    raw=[]
    times=[]
    peak={"allocated":0,"reserved":0}
    valid_sum=0
    native_first=None
    for i,((valid,keys),row) in enumerate(zip(tape,rows,strict=True),1):
        v=row["values"]
        valid_sum+=valid
        assert row["step"]==i and row["owned_so_far"]==valid_sum
        assert v["valid_targets"]==valid and v["optimizer_applied"] is True
        assert v["scale_after"]>=v["scale_before"]>0
        qs=trace_identity(v["relation"],keys)
        counts["ordered_query_occurrences"]+=len(qs)
        counts["all_causal_keys_for_queries"]+=sum(q+1 for q in qs)
        counts["nondegenerate_steps"]+=bool(qs)
        rel=v["relation"]["raw_losses"]["relation"]
        assert math.isfinite(rel) and rel>0
        raw.append(rel)
        err=abs(v["objective"]-(.5*v["task_ce_sum"]+.5*v["kd_sum"])/valid-coeff*rel)
        errors.append(err)
        assert row["wall_s"]>0 and v["synchronized_complete_step_wall_s"]>0
        times.append(v["synchronized_complete_step_wall_s"])
        for k in peak:
            mem=v["gpu_memory"]
            assert mem["peak_bytes"][k]>=mem["baseline_bytes"][k]>=0
            assert mem["peak_delta_bytes"][k]==mem["peak_bytes"][k]-mem["baseline_bytes"][k]
            peak[k]=max(peak[k],mem["peak_bytes"][k])
        if i==1:
            native_first=[v["task_ce_sum"],v["kd_sum"]]
            assert native_first==[3482.75341796875,2587.0029296875]
    assert max(errors)<1e-6 and valid_sum==sum(valid for valid,_ in tape)
    if prefix is None:
        assert valid_sum==32976
        assert counts=={"ordered_query_occurrences":507,"all_causal_keys_for_queries":1393,"nondegenerate_steps":127}
    assert gate["limits"]["max_utility_updates"]==127
    return {"scope":"terminal" if prefix is None else "partial prefix only","n_fit_terms":len(rows),"calibration_lambda":coeff,"calibration_norms_R1_Mini":norms,
            "first_ce_and_kd_sums_match_three_controls":native_first,"fit_owned":valid_sum,
            "step_objective_max_abs":max(errors),"raw_kl_range":[min(raw),max(raw)],
            "fit_term_identity_counts":dict(counts),"synchronized_step_seconds_sum":math.fsum(times),
            "max_allocated_reserved_bytes":peak}
