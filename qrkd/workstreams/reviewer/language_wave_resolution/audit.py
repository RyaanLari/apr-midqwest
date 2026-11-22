"""Read frozen catalogue, dependencies and numerical returns; no models, endpoints or searches run."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

BASE="fc7d2ec29ff39f88529901f38725b6c822d78adb"
SOURCES={"questions":BASE+":research/questions.json","tasks":BASE+":research/tasks.json","state":BASE+":state/campaign.json",
    "wave":BASE+":state/language_wave.json","m1":BASE+":workstreams/reviewer/milestone1/gtx_final_inspector.json",
    "warm":BASE+":workstreams/reviewer/language_warm_suffix/terminal_result.json","l2":BASE+":workstreams/reviewer/language_row_l2/terminal_results.json",
    "sources":BASE+":workstreams/quantum_extensions/language_minilm_cost/result.json",
    "utility":BASE+":workstreams/reviewer/language_efficiency/utility_return.json",
    "gpu_profile":BASE+":workstreams/tensor_networks/language_step_profile_review/REPORT.md",
    "classical_control":BASE+":research/protocols/CTRL-001-PREP-D1-Language.md",
    "p1":BASE+":research/protocols/PROTO-001-P1.md","base_stage":BASE+":workstreams/classical_baselines/reports/BASE-002_D1_W2_stage1.md",
    "teacher_id":"c513dc7ff11ca62273e86d173fcfff16b4a16f95:workstreams/quantum_extensions/language_warm_teacher_identity_review/FIELD_REVIEW.json",
    "hs1_decision":"01cfbbac804e8cfcd584281b1f5f9347c6576928:workstreams/experiments/language_local_observable_review/EVIDENCE.json",
    "hs1":"3d00d7aaa7ce6cffd257b4551c0f4203ebb57ca7:workstreams/classical_baselines/language_local_observable/PROTOCOL.md"}
def blob(ref):return subprocess.check_output(["git","show",ref])
def find_named(node, name):
    if isinstance(node,dict):
        for key,value in node.items():
            if key==name: yield value
            yield from find_named(value,name)
    elif isinstance(node,list):
        for value in node: yield from find_named(value,name)

def run():
    raw={k:blob(v) for k,v in SOURCES.items()}
    j={k:json.loads(v) for k,v in raw.items() if SOURCES[k].endswith(".json")}
    tasks,q,s=j["tasks"]["tasks"],j["questions"]["questions"],j["state"]
    status={x["id"]:s["tasks"].get(x["id"],{}).get("status",x["status"]) for x in tasks}
    qstatus={x["id"]:s["questions"].get(x["id"],{}).get("status",x["status"]) for x in q}
    assert len(tasks)==46 and len(q)==30 and sum(x=="accepted" for x in status.values())==32
    assert Counter(qstatus.values())=={"supported":18,"inconclusive":1,"open":10,"blocked":1}
    parents={t["id"]:[p for p in t["depends_on"] if status[p]!="accepted"] for t in tasks if status[t["id"]]!="accepted"}
    warm=j["warm"];l2=j["l2"]
    names=["warm_ordinary_kd","warm_sparse_r1_lambda4"]
    rows={n:{k:warm["arms"][n][k] for k in ("mean_nll","perplexity","restore_wall_s","whole_arm_wall_s","synchronized_fit_wall_s_sum","whole_scoring_wall_s","peak_gpu_memory_bytes","scoring_peak_gpu_bytes","owned_suffix_targets","valid_tokens")} for n in names}
    assert all(rows[names[0]][k]<rows[names[1]][k] for k in ("mean_nll","whole_arm_wall_s","synchronized_fit_wall_s_sum"))
    assert all(rows[names[0]]["peak_gpu_memory_bytes"][k]<rows[names[1]]["peak_gpu_memory_bytes"][k] for k in ("allocated","reserved"))
    spent=warm["wave_after_s"]
    assert warm["pid"]==9576 and 639<spent<640
    assert list(find_named(j["wave"],"campaign_prior_debit_s"))==[249.47322739998344]
    return {"target":"prospective language-wave routing audit","status":"routing evidence only; zero new training or scoring",
      "catalogue_snapshot":BASE,"native_reviewer":"01a20188-c71a-7c51-9938-ddccdca93cd0",
      "question_counts":dict(Counter(qstatus.values())),"question_states":qstatus,"task_counts":dict(Counter(status.values())),
      "outstanding_official_task_dependencies":parents,
      "time_budget":{"cumulative_remote_gpu_s":spent,"residual_four_hour_wave_s":14400-spent,"initial_pilot_upper_limit_s":3600,"completed_initial_pilot_s":list(find_named(j["wave"],"campaign_prior_debit_s"))[0],"initial_pilot_complete":True},
      "same_run_observed_warm_quality_cost":rows,"warm_measured_R1_extra_arm_wall_s":rows[names[1]]["whole_arm_wall_s"]-rows[names[0]]["whole_arm_wall_s"],
      "warm_R1_minus_KD_nats":warm["contrasts"]["primary"]["delta_nats_per_target"],
      "warm_ordinary_vs_strong_R1_article_percentile_interval":warm["contrasts"]["primary"]["descriptive_article_bootstrap_95"],
      "m1_trig_minus_KD_by_seed":[v["trig_minus_kd_nll"] for v in j["m1"]["paired"]],
      "l2_minus_ordinary_at_127":l2["article_evidence"]["comparisons"]["ordinary_kd"]["primary"]["delta_nats_per_target"],
      "inputs":{k:{"git":SOURCES[k],"sha256":sha256(v).hexdigest()} for k,v in raw.items()}}
if __name__=="__main__":
    Path(sys.argv[1]).write_bytes((json.dumps(run(),indent=2,allow_nan=False)+"\n").encode())
