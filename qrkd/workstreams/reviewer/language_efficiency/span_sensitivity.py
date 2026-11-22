"""Identify the pre-score 26-article span sensitivity from already retained identity metadata."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

SOURCE="39da025c643a7951e286de42214c031dc3181b94"
def blob(path):
    return subprocess.check_output(["git","show",SOURCE+":"+path])
def h(raw):
    return hashlib.sha256(raw).hexdigest()
def d(obj):
    return h(json.dumps(obj,separators=(",",":"),ensure_ascii=False,sort_keys=True).encode())

def seal(folder):
    raw=blob("workstreams/tensor_networks/language_dev_custody/sealed.json")
    assert h(raw)=="586ae456727884f020124c7512e0f81822a1d1fee131a5865a771570c63fd437"
    study=json.loads(raw)
    inventory=json.loads(blob("workstreams/tensor_networks/transfer_overlap/raw_inventory.json"))["files"]
    def records(name):
        zipped=(folder/name).read_bytes()
        assert h(zipped)==inventory[name]["sha256"]
        return [json.loads(v) for v in gzip.decompress(zipped).splitlines()]
    index=records("document-index.jsonl.gz")
    matches=records("matches-32.jsonl.gz")
    rows={v["source_group"]:v for v in study["cases"]}
    hit={key:set() for key in rows}
    for m in matches:
        occ=m["occ"]
        if not any(index[i]["lane"]=="wikitext2.train" and index[i]["p1_physical"] for i,_ in occ):
            continue
        for i,pos in occ:
            meta=index[i]
            key=meta["source_group"]
            if key in rows and meta["lane"]=="wikitext2.dev":
                hit[key].update(range(pos+1,pos+32))
    exclude=[{**rows[k],"shared_predictable_interior_positions":len(v)} for k,v in hit.items() if v]
    kept=[r for r in study["cases"] if not hit[r["source_group"]]]
    assert len(kept)==26 and len(exclude)==2 and sum(r["shared_predictable_interior_positions"] for r in exclude)==402
    owners=[(r["document_id"],j) for r in kept for j in range(1,r["tokens"])]
    assert len(owners)+sum(r["owned_targets"] for r in exclude)==study["candidate_owned"]==118080
    return {"custody_source":SOURCE,"custody_sha256":h(raw),"primary_articles":28,"primary_owned_targets":118080,
            "source_scope":"W2 public validation; no model or scorer access","filter":"exclude entire recipient article with at least one exact 32-token span shared with a W2 P1 fit article, prior retained span census",
            "two_excluded":exclude,"sensitivity_articles":len(kept),"sensitivity_owned_targets":len(owners),"ordered_sensitivity_ids":[r["document_id"] for r in kept],
            "ordered_sensitivity_ids_sha256":d([r["document_id"] for r in kept]),"ordered_sensitivity_owners_sha256":d(owners),
            "decision":"Apply the original token-weighted arm contrasts to these 26 rows from the primary predictions. Report as predeclared sensitivity; all 28 retain their primary roles. No candidate or dose selection from this subset."}

if __name__=="__main__":
    print(json.dumps(seal(Path(sys.argv[1])),indent=2))
