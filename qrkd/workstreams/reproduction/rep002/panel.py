"""Verify every retired rolling checkpoint before proposing the one-use REP-only panel to custody."""
import argparse
import json
from pathlib import Path

from recipe import P, emit, immutable, sha

def verify_panel(output):
    manifest=emit(output)
    plans=json.loads(Path(__file__).with_name("registered_plans.json").read_bytes())
    files=[]
    queue_hash=sha(output/"queue.json")
    for job in manifest["jobs"]:
        folder=output/"fits"/job["id"]
        receipt=json.loads((folder/"completed.json").read_bytes())
        cp=folder/"checkpoint.pt"
        spec=P["datasets"][job["corpus"]]
        expected=next(p for p in plans[job["corpus"]] if p["seed"]==job["seed"])
        if (receipt["id"]!=job["id"] or receipt["queue_sha256"]!=queue_hash
            or receipt["checkpoint_sha256"]!=sha(cp)
            or receipt["config_sha256"]!=job["configuration_sha256"]
            or receipt["source"]["corpus_sha256"]!=spec["train_sha256"]
            or receipt["source"]["sources"]["revision"]!=P["teacher"]["revision"]
            or receipt["after_cursor"]!={"epoch":3,"document":0,"window":0}
            or receipt["totals"]["valid_targets"]!=spec["train_targets"]*3
            or any(receipt["realized_schedule"][k]!=expected[k] for k in ("owned","windows","steps","order_sha256"))
            or receipt["initial_receipt_sha256"]!=sha(folder/"initial.json")
            or (folder/"initial.json").read_bytes()!=(output/"paired"/f'{job["corpus"]}-{job["seed"]}.json').read_bytes()):
            raise ValueError("Incomplete, inconsistent or modified final panel: "+job["id"])
        files.append({"id":job["id"],"checkpoint_sha256":receipt["checkpoint_sha256"],
                      "completion_receipt_sha256":sha(folder/"completed.json")})
    return {"queue_sha256":queue_hash,"jobs":files,"teacher":P["teacher"],
            "development_teacher_endpoints":manifest["development_teacher_endpoints"],
            "authorized_official_score":False,"official_rows_opened":0}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    a=p.parse_args()
    print(immutable(a.receipt,verify_panel(a.output)))
