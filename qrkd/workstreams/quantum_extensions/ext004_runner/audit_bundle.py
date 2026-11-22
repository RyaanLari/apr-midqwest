"""Retain a compact verifiable accession after the engineering suite."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

from core import D,HERE,ROOT,code_id,file_sha,read,require,save,setup


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    setup()
    raw=a.raw.resolve()
    real=read(raw/"real-replay.json")
    check=read(raw/"gate.json")
    syn=read(raw/"synthetic.json")
    costs=read(raw/"synthetic-costs.json")
    methods=costs["method_costs"]
    require(len(methods)==21 and all(len(v)==8 for v in methods.values()),"Miniature study incomplete")
    require(len(costs["paired_costs"])==46,"Cost comparison incomplete")
    rel={arm:[v["student_gradient_sentinel"]["student_feature_gradient_norm"] for v in recs]
         for arm,recs in methods.items() if arm!="KD"}
    require(all(all(x>0 for x in vals) for vals in rel.values()),"Degenerate synthetic relation gradient")
    require(all(not v["student_gradient_sentinel"]["teacher_target_requires_grad"] for k,rr in methods.items() if k!="KD" for v in rr),
            "Trainable teacher target")
    files={p.relative_to(raw).as_posix():{"bytes":p.stat().st_size,"sha256":file_sha(p)} for p in sorted(raw.rglob("*"))
           if p.is_file() and p.name!="raw-inventory.json"}
    manifest=save(raw/"raw-inventory.json",files)
    save(a.out,{"utc":datetime.now(timezone.utc).isoformat(),"engineering_raw":str(raw),"raw_files":len(files),
                "raw_bytes":sum(x["bytes"] for x in files.values()),"raw_inventory_sha256":manifest,
                "runtime_source":code_id(),"real_training_only_replay":real,"synthetic":syn,
                "synthetic_cost_file_sha256":file_sha(raw/"synthetic-costs.json"),
                "synthetic_minimum_relation_vjp_norm":min(v for values in rel.values() for v in values),
                "synthetic_maximum_relation_vjp_norm":max(v for values in rel.values() for v in values),
                "synthetic_liveness_checks":sum(map(len,rel.values())),
                "synthetic_sum_update_wall_s":sum(v["trace_update_seconds"] for rr in methods.values() for v in rr),
                "synthetic_sum_target_cache_access_s":sum(v["cache_access_s"] for rr in methods.values() for v in rr),
                "synthetic_max_objective_transfer_roundoff":costs["max_objective_roundoff"],
                "actual_current_cli_exit":check["actual_production_gate_exit_code"],"guard_sha256":file_sha(raw/"gate.json"),
                "signed_review_inputs":len(check["input_transports"]),"actual_release":False,"real_dev_scores":0,"real_USPS_archives_opened":0})


if __name__=="__main__":
    main()
