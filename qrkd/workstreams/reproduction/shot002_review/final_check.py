"""Check the independent estimates against the immutable final producer accession and analysis bytes."""
import hashlib
import json
import subprocess
from pathlib import Path
from sign import ROOT,MEAS,blob

PRODUCER="85288823fa83a81ef50bcd3f62ee4e254a1c38b7"
MEASUREMENTS="1b8dfa7005d6b3606c44c898c8a17833c3cbd127"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=="__main__":
    own=json.loads(blob(MEASUREMENTS,MEAS))
    record=json.loads(blob(PRODUCER,"research/evidence/SHOT-002-T1.json"))
    worker=Path(record["runs"][0]["worker_raw"]).parent.parent
    path=worker/record["summary"]
    assert sha(path)==record["summary_sha256"]
    summary=json.loads(path.read_bytes())
    count=0;max_error=0.
    for d in ("mnist","wikitext"):
        original=summary[d]; independent=own["domains"][d]
        assert original["manifest_sha256"]==independent["manifest_sha256"]
        assert original["finite_training_updates"]==independent["updates"]
        for cell in original["sampled"]:
            for label in ("physical_vs_exact","physical_vs_gaussian","gaussian_vs_exact"):
                c=cell[label];v=c["paired_interval"]
                match=next(line for line in independent["contrasts"] if line["lane"]=="primary" and line["arm"]==c["arm"] and line["ref"]==c["reference"])
                check=match["simultaneous"] or match["nominal"]
                assert v["family"]==check["family"] and len(v["individual"])==len(check["effects"])
                errors=[abs(a-b) for a,b in zip(check["effects"]+check["ci"],v["individual"]+[v["lower"],v["upper"]])]
                max_error=max(max_error,max(errors)); count+=1
    assert count==30 and max_error<1e-10
    result={"producer":PRODUCER,"measurements":MEASUREMENTS,"summary_sha256":sha(path),"intervals":count,
        "maximum_seed_or_interval_difference":max_error,"producer_id":"01a20188-8adf-7962-964e-10b5ba767bea",
        "reviewer_id":"01a20188-2cce-7e81-8618-62c82476ec7f","raw":"artifacts/shot002-review-r1-20261122",
        "retained_diagnostic":"The preliminary source audit stopped on a Markdown file containing one trailing CRLF among LF lines; exact producer checkout SHA and Git-normalized blob subsequently both matched. No training outcome changed."}
    (ROOT/"workstreams/reproduction/attempts/SHOT-002-independent-R1.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(count,max_error)
