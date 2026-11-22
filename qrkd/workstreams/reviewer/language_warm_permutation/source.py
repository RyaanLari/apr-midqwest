"""Bind the permutation package to original Git blobs, fit tape and physical source."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
from articles import OLD, OLD_SHA, old_endpoints
from types import ModuleType

PRODUCER="6e7ea0b5036d9a26975516c87d25ec3651735528"
PKG=PRODUCER+":workstreams/experiments/language_warm_permutation/"
WARM="c1e382dcadf78707d074857570df2f1045529931:workstreams/experiments/language_warm_suffix/"
WIT="e4ec6c1e2010b60bba24b0d8e8a5d958cbeb1566:workstreams/tensor_networks/language_warm_suffix/"
MAP="b70ab53eb1169c490934aa56e43d40ac211c2807:workstreams/quantum_extensions/language_warm_permutation_review/MAP_REVIEW.json"
REG="703fa7b:research/protocols/W2-WARM-PERM-R1-registration.json"
HOST="edb797e:handoff/language-minilm-v1/peer/w2-warm-perm-r1/PROBE.json"

def blob(ref): return subprocess.check_output(["git","show",ref])
def sha(data): return hashlib.sha256(data).hexdigest()
def doc(ref): return json.loads(blob(ref))


def run():
    prefix=OLD.rsplit("/",1)[0]+"/"
    refs={"run_permuted.py":PKG+"run_permuted.py","route.py":PKG+"route.py","registration":REG,
          "target_bank.py":"8ec5a1e:workstreams/tensor_networks/language_warm_permutation/target_bank.py",
          "suffix_witness.json":WIT+"full-suffix.json","restore.py":WIT+"restore.py",
          "intact_first_progress":prefix+"warm_sparse_r1_lambda4-FIRST.json",
          "prior_warm_terminal_review":"a62a1f0:workstreams/reviewer/language_warm_suffix/TERMINAL_REVIEW.json",
          "run_suffix.py":WARM+"run_suffix.py","native_suffix.py":WARM+"native_suffix.py",
          "amp_observer.py":"bf16403:workstreams/experiments/language_minilm_recovery/amp_observer.py"}
    hashed={k:sha(blob(v)) for k,v in refs.items()}
    g=doc(PKG+"gate-template.json"); reg=doc(REG); m=doc(MAP); host=doc(HOST)
    assert g["source_sha256"]==hashed and len(hashed)==11
    assert g["status"].startswith("awaiting") and not g["owner_custody_ref"] and not any(g["independent_review"].values())
    assert reg["updates"]==127 and reg["fit_targets"]==32779 and reg["ordered_relation_occurrences"]==504
    assert g["owner"]==reg["owner"] and g["verified_host_preflight_sha256"]==sha(blob(HOST))
    assert host["absent_before"] and host["absent_after"] and not host["nvidia_smi_compute_pids"]
    assert g["assignment_sha256"]==m["plan_sha256"] and g["development_ownership_sha256"]==reg["development_ownership_sha256"]
    assert g["limits"]["initial_pilot_prior_gpu_s"]==249.47322739998344 and g["limits"]["campaign_prior_gpu_s"]==639.0812273999909
    assert [g["limits"][k] for k in ("max_applied_updates","max_utility_updates","max_amp_skips","max_evaluation_targets","max_utility_wall_s")]==[127,131,4,118080,300]

    start=doc(refs["intact_first_progress"])["first_applied_event"]
    with ZipFile(io.BytesIO(blob(OLD))) as data:
        journal="W2-WARM-R1-SUFFIX/warm_sparse_r1_lambda4/fit-attempts.jsonl"
        assert json.loads(data.read(journal).splitlines()[0])==start and sha(blob(OLD))==OLD_SHA
    mod=ModuleType("independent_perm_source_check")
    exec(compile(blob(refs["target_bank.py"]),"target_bank.py","exec"),mod.__dict__)
    rows=mod.build_rows(doc(refs["suffix_witness.json"])["rows"])
    active=[r for r in rows if r["pair_occurrences"]]
    assert len(active)==126 and len(rows)==127 and {r["step"] for r in active}=={r["donor_step"] for r in active}
    assert all(r["step"]!=r["donor_step"] and r["pair_indices"]==[[0,1],[1,2],[0,1],[2,3]] for r in active)
    assert rows[36]["step"]==164 and rows[36]["donor_step"] is None and sum(r["article_id"]!=r["donor_article_id"] for r in active)==111
    return {"producer":PRODUCER,"source_sha256":hashed,"frozen_refs":refs,"map_review":MAP,"map_review_sha256":sha(blob(MAP)),
            "host_preflight":HOST,"host_sha256":sha(blob(HOST)),"native_first_total":{"owners":start["owned_targets"],
            "ce_sum":start["values"]["task_ce_sum"],"kd_sum":start["values"]["kd_sum"]},
            "active_donor_windows":len(active),"empty_step":164,"all_126_donors_used_once":True,"cross_article":111,
            "inert_template_sha256":sha(blob(PKG+"gate-template.json")),"limits":g["limits"]}

if __name__=="__main__":
    Path(sys.argv[1]).write_bytes((json.dumps(run(),indent=2,allow_nan=False)+"\n").encode())
