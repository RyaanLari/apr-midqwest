"""Bind the independently retained G1 timings, exact corpus census, and portable configuration bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import math
import subprocess
from recipe import ROOT, P, emit, immutable, sha


def seal(raw, canonical, comparison):
    census = json.loads((raw/"census.json").read_bytes())
    portable = emit(raw/"portable")
    original = json.loads((raw/"queue.json").read_bytes())
    for field in original:
        if field!="protocol_sha256" and original[field]!=portable[field]:
            raise ValueError("The original and portable execution recipes differ")
    g1 = canonical/"artifacts/eval-001-g1-gpt2-replay/stages.jsonl"
    if sha(g1)!="dddcfc2ddfa7ee3f8d6cb1ca238d85d5ba135e18c81724569ab27a8558ab9fec":
        raise ValueError("G1 source differs")
    stages=[json.loads(line) for line in g1.read_bytes().splitlines()]
    rates=[r["valid_tokens_per_second"] for r in stages if r["status"]=="succeeded"]
    times=[r["wall_seconds"] for r in stages if r["status"]=="succeeded"]
    journal=canonical/"artifacts/TRAIN-001-L1-20261122/steps.jsonl"
    sample=journal.read_bytes().splitlines(keepends=True)
    bytes_per_event=sum(map(len,sample))/len(sample)
    cp=comparison/"trial"/"trial__development__ordinary_kd__s0__104729"/"student.latest.pt"
    size=cp.stat().st_size
    if size!=364170975:
        raise ValueError("Earlier native production checkpoint differs in size")
    comp=[]
    for path in sorted(comparison.rglob("receipt.json")):
        receipt=json.loads(path.read_bytes())
        frozen = {f"trial__development__{arm}__s{hp}__{seed}" for arm in ("ordinary_kd","dense_fidelity_r1")
                  for hp,seed in ((0,104729),(0,104759),(1,104729))}
        if receipt.get("job_id") in frozen and receipt.get("steps")==127:
            comp.append({"job":receipt["job_id"],"seconds":receipt["active_wall_s"],
                         "steps":receipt["steps"],"training_tokens":receipt["owned_train_tokens"],
                         "receipt_sha256":sha(path)})
    plans={c:v["plans"] for c,v in census["datasets"].items()}
    fits=len(P["arm_order"])*len(P["paired_seeds"])
    steps=sum(v[0]["steps"]*fits for v in plans.values())
    targets=sum(v[0]["owned"]*fits for v in plans.values())
    nfits=len(portable["jobs"])
    forecast={"total_steps":steps,"total_training_targets":targets,
       "target_rate_scenario_hours":sorted(targets/r/3600 for r in rates),
       "full_window_step_time_scenario_hours":sorted(steps*s/3600 for s in times),
       "retained_optimizer_bytes_scenario":nfits*size,"additional_single_atomic_save_bytes":size,
       "sample_journal_bytes_per_step":bytes_per_event,"illustrative_journal_bytes":math.ceil(steps*bytes_per_event),
       "storage_and_rate_limits":"Geometric scenarios only. All actual batch lengths and costs vary; startup, evaluation, I/O and queue waits excluded."}
    basis={"earlier_g1_stages_sha256":sha(g1),"g1_stages":stages,"earlier_checkpoint_bytes":size,
           "comparator_receipts":comp,"earlier_journal_sha256":sha(journal),"earlier_journal_rows":len(sample)}
    immutable(raw/"cost.json",{"forecast":forecast,"basis":basis})
    immutable(raw/"registered_plans.json",plans)
    return forecast


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","canonical","comparison"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(seal(a.raw,a.canonical,a.comparison),indent=2))
