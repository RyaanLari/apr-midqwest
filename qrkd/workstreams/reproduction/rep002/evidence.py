"""Materialize a content-addressed, protected-free preparation manifest from the retained receipts."""
import argparse
import json
from pathlib import Path
import subprocess
from recipe import immutable, sha

def evidence(raw):
    paths=sorted(p for p in raw.rglob("*") if p.is_file() and p.name!="evidence.json")
    files={p.relative_to(raw).as_posix():{"sha256":sha(p),"bytes":p.stat().st_size} for p in paths}
    indexed=immutable(raw/"evidence.json",{"files":files,"model_scored_official_rows":0})
    read=lambda name: json.loads((raw/name).read_bytes())
    return {"task":"REP-002","stage":"prospective SPEC-002/PROTO-001 preparation",
            "scientific_launch":False,"official_scoring":False,
            "thread":"01a20188-2cce-7e81-8618-62c82476ec7f",
            "scientific_protocol":"b1f1e6ccd88e5ed2d258f5b4d7e474d9b374f82e",
            "source_census_code":"868d210453d2b460b7276f36b49ee815b831cd80",
            "source_census_sha256":files["census.json"]["sha256"],
            "executable_before_report":"4a2c13cf5a69e475cee7b8137af1eeba60143278",
            "all_payloads":len(files),"all_payloads_manifest_sha256":indexed,"raw":str(raw.resolve()),
            "portable_queue_sha256":files["portable/queue.json"]["sha256"],
            "initial_windows_queue_sha256":files["queue.json"]["sha256"],
            "seed_schedule_sha256":files["registered_plans.json"]["sha256"],
            "cost_sha256":files["cost.json"]["sha256"],
            "fixture":read("fixture.json"),"fixture_sha256":files["fixture.json"]["sha256"],
            "retained_failed_fixture":read("failed-fp32-fixture.json"),
            "underlying_resume_sha256":files["synthetic-resume/metrics.json"]["sha256"],
            "underlying_resume":read("synthetic-resume/metrics.json")["metrics"]["resume"],
            "table_fixture":read("table-fixture.json"),
            "preparation_runtime_exception":"A source-table fixture invocation in base Anaconda Python encountered a SciPy/NumPy ABI mismatch before evaluation. The pinned project Python reran the identical fixture."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    print(immutable(a.output,evidence(a.raw)))
