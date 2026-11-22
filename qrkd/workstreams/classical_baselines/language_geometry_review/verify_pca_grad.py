"""Verify CPU8 gradient moments and fit-only custody without a model forward."""
import argparse
import json
import math
import statistics

from verify_pca import (HELD, PAIRS, RESULT as GEOMETRY, PCA, blob,
                        custody, fit_split, json_blob, sha)

RESULT="952b87aa6f35e69e8e4086cef77891d93fca9441"
RELEASE="011be4dbbd0b045b8708385b98353e751bbd7133"
PACK="handoff/language-minilm-v1/pca-probe/"
PEER="handoff/language-minilm-v1/peer/w2-pca-r1-grad-v1/"


def near(a,b,atol=2e-12):
    assert math.isclose(a,b,rel_tol=2e-12,abs_tol=atol),(a,b)


def moments(rows):
    a=math.hypot(*(r["reference_l2"] for r in rows))
    b=math.hypot(*(r["comparison_l2"] for r in rows))
    dot=math.fsum(r["signed_dot"] for r in rows)
    d=math.hypot(*(r["difference_l2"] for r in rows))
    near(d*d,a*a+b*b-2*dot,atol=1e-10)
    return dict(reference_l2=a,comparison_l2=b,signed_dot=dot,difference_l2=d,
                ratio=b/a,cosine=dot/(a*b),relative_difference=d/a)


def layer(name):
    parts=name.split(".")
    return ".".join(parts[:3] if parts[1]=="h" else parts[:2])


def aggregate(entry):
    leaves=entry["by_parameter"]
    assert len(leaves)==76 and "transformer.wte.weight" in leaves and "lm_head.weight" not in leaves
    assert sum(x["elements"] for x in leaves.values())==30_339_456
    assert all(math.isfinite(v) for x in leaves.values() for k,v in x.items() if v is not None)
    for x in leaves.values():
        assert x["elements"]>0
        near(x["difference_l2"]**2,x["reference_l2"]**2+x["comparison_l2"]**2-2*x["signed_dot"],atol=1e-10)
    groups={k:moments([r for name,r in leaves.items() if layer(name)==k])
            for k in dict.fromkeys(map(layer,leaves))}
    assert len(groups)==9 and groups.keys()==entry["by_layer"].keys()
    overall=moments(list(leaves.values()))
    for actual,signed in [(overall,entry["all"])]+[(m,entry["by_layer"][k]) for k,m in groups.items()]:
        for k,v in actual.items():
            near(v,signed[k])
    return overall,groups,tuple((k,v["elements"]) for k,v in leaves.items())


def audit():
    checks={f:sha(blob(f"{RESULT}:{PEER}{f}")) for f in
            ("gradient.json","outer.json","EXECUTION.json","ACK.json","LAUNCH-START.json")}
    g=json_blob(RESULT,PEER+"gradient.json")
    e=json_blob(RESULT,PEER+"EXECUTION.json")
    o=json_blob(RESULT,PEER+"outer.json")
    ack=json_blob(RESULT,PEER+"ACK.json")
    launch=json_blob(RELEASE,PACK+"GRAD-LAUNCH.json")
    start=json_blob(RESULT,PEER+"LAUNCH-START.json")
    basis=sha(blob(f"{GEOMETRY}:{PCA}frozen-bases.npz"))
    source_hash=sha(blob(f"{RELEASE}:{PACK}gradient.py"))
    assert source_hash==sha(blob(launch["source"]))==g["runner_sha256"]==e["code_sha256"]==launch["runner_sha256"]
    assert g["protocol"]==launch["protocol"]=="65878cb0fb7f1b08a73788f23ed31eca87b19103"
    assert e["release"]==RELEASE and all(e[k]==v for k,v in start.items())
    assert e["gradient_sha256"]==checks["gradient.json"] and e["outer_sha256"]==checks["outer.json"]
    assert e["gradient_bytes"]==len(blob(f"{RESULT}:{PEER}gradient.json")) and o==e["process"]
    assert e["launch_sha256"]==sha(blob(f"{RELEASE}:{PACK}GRAD-LAUNCH.json"))
    assert basis==g["source"]["basis_sha256"]==ack["basis_file_sha256"]==launch["basis_sha256"]
    assert ack["basis_bytes_match_committed_blob"] and ack["registered_batch_ids"]==list(HELD)
    assert e["operator"]==ack["owner_native"]==launch["owner"] and e["affinity"]==g["cpu_affinity"]==[8]
    assert e["threads"]==1 and set(o["numerical_thread_environment"].values())=={"1"}
    assert o["exit_code"]==o["active_at_exit"]==0 and o["termination_reason"] is None
    assert max(g["wall_s"],0)<o["outer_wall_s"]<o["wall_max_s"]==900
    assert g["peak_working_set_bytes"]<=o["sampled_peak_job_tree_working_set_bytes"]<o["memory_exclusive_bound_bytes"]
    assert o["peak_job_committed_bytes"]<o["hard_job_commit_limit_bytes"]<o["memory_exclusive_bound_bytes"]
    assert all(p["affinity"]==[8] for p in o["observed_processes"].values())

    _,prior,enrolled,_=custody()
    split=fit_split(enrolled,prior)
    assert g["source"]["source_tape_sha256"]==prior["source"]["fit_tape_sha256"]
    assert g["source"]["geometry_source"]==GEOMETRY
    assert g["source"]["teacher_file_sha256"]==prior["source"]["pretrained_teacher"]
    assert g["student_state_before_after"]==prior["source"]["initialized_student"]
    assert g["teacher_state_before_after"]=="60cf43970898870a23f76aaf30123b578c8deb012f8ba74cab5848eabdb080f2"
    assert set(g["rng_before_after"])=={"python","numpy","torch"} and all(len(v)==64 for v in g["rng_before_after"].values())
    assert g["source"]["model_forwards_scope"]=="train-only"
    assert g["parameter_updates"]==0 and g["model_forwards_per_role"]==12 and not g["cuda_initialized"] and not g["smoke"]
    assert g["unique_parameters"]==g["source"]["expected_unique_parameters"]==30_339_456
    assert g["unique_trainable_tensors"]==76 and g["tied_lm_head"]
    assert tuple(map(int,g["cases"]))==HELD and split["basis_fit_predictor_keys"]==749

    summaries={}
    rosters=[]
    for batch in HELD:
        n=str(batch); x=g["cases"][n]
        m,layers,names=aggregate(x["base_vs_lambda4"]); rosters.append(names)
        assert x["owned"]==split["held"][n]["fit_metadata_keys"]==256
        pin=enrolled[batch]
        assert len(pin["ids_attention_owned_sha256"])==64 and len(pin["full_B4"])==len(pin["keys"])==4
        assert all(w["end"]-w["start"]==128 and w["end"]-w["first_owned"]==64 for w in pin["full_B4"])
        assert all(k["document_id"]==pin["full_B4"][0]["document_id"] and
                   pin["full_B4"][0]["first_owned"]-1<=k["offset"]<pin["full_B4"][0]["end"]-1 for k in pin["keys"])
        assert x["raw_anchor_max_abs_vs_archive"]=={"student":0,"teacher":0}
        edge=x["auxiliary"]
        assert len(edge["student_minus_teacher"])==len(PAIRS)==4
        for role in ("student","teacher"):
            v=edge[role]; scores=v["scores"]
            assert len(scores)==4 and scores[0]==scores[2] and all(0<=a<=1 for a in scores)
            vgrad=v["signed_wire_derivatives"]
            assert len(vgrad)==4 and vgrad[0]==vgrad[2] and all(len(row)==4 and all(map(math.isfinite,row)) for row in vgrad)
            assert v["below_01"]==sum(s<.01 for s in scores) and v["above_99"]==sum(s>.99 for s in scores)
        residual=[a-b for a,b in zip(edge["student"]["scores"],edge["teacher"]["scores"])]
        for y,z in zip(residual,edge["student_minus_teacher"]):
            near(y,z,atol=6e-8)
        near(x["weighted_relation"],4*edge["raw_huber"],atol=1e-7)
        near(x["weighted_relation"],2*sum(r*r for r in residual)/len(residual),atol=2e-7)
        near(x["base_loss"],(x["base_ce"]+x["base_temperature2_kd"])*.5,atol=1e-6)
        row=dict(owned=x["owned"],moments=m,component_moments=layers,wall_s=x["wall_s"],
                 role_wraps={role:edge[role]["wraps"] for role in ("student","teacher")},
                 signed_residuals=residual)
        if batch==34:
            comparison=x["dense_check"]
            assert comparison["by_parameter"]=={} and comparison["unused_in_graph"]==[[],[]]
            assert comparison["by_layer"].keys()==layers.keys()
            dense=moments(list(comparison["by_layer"].values()))
            for key,val in dense.items():
                near(val,comparison["all"][key])
            assert x["dense_check"]["pass"]
            assert x["dense_check"]["score_max_abs"]<=3e-6
            assert x["dense_check"]["maximum_coordinate_difference"]<=3e-6
            assert dense["relative_difference"]<=3e-4 and dense["cosine"]>=.99999
            row["dense_check"]={**dense,**{k:x["dense_check"][k] for k in
                                     ("score_max_abs","maximum_coordinate_difference")}}
        else:
            assert x["dense_check"] is None
        summaries[n]=row
    assert all(r==rosters[0] for r in rosters)
    median=statistics.median(x["moments"]["ratio"] for x in summaries.values())
    near(median,g["median_norm_ratio"]); near(median,e["median_norm_ratio"])
    passed=.01<=median<=.10
    assert not passed and g["passes"] is e["passes"] is g["median_in_band"] is passed
    return dict(status="verified_fixed_strength_gate_failed",source_receipt=RESULT,release=RELEASE,
                source_runner_sha256=source_hash,basis_sha256=basis,input_sha256=checks,
                seed=104729,registered_band=[.01,.10],median=median,eligible=passed,
                signed_remote_cpu8_wall_s=o["outer_wall_s"],remote_peak_working_set_bytes=o["sampled_peak_job_tree_working_set_bytes"],
                remote_peak_commit_bytes=o["peak_job_committed_bytes"],local_model_forwards=0,
                local_gradient_coordinates=False,by_batch=summaries)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output")
    ns=p.parse_args()
    value=json.dumps(audit(),indent=2,allow_nan=False)+"\n"
    if ns.output:
        with open(ns.output,"x",encoding="utf-8",newline="\n") as f:
            f.write(value)
    else:
        print(value,end="")
