"""Cross-check the compact's original member paths and hashes against every native arm completion."""
import hashlib
import json
from pathlib import Path
import subprocess

here=Path(__file__).resolve().parent
sources=json.loads((here/"CONFIRMATION_SOURCES.json").read_bytes())
def checked(ref, sha):
    blob=subprocess.check_output(["git","show",ref])
    if hashlib.sha256(blob).hexdigest()!=sha:
        raise ValueError("Digest of native receipt changed.")
    return json.loads(blob)
def document(which):
    row=sources[which]
    return checked(row["ref"],row["sha256"])

technical=document("union")
assert technical["distinct_final_pairs"]==11 and technical["distinct_final_arms"]==22
members=document("members")
inventory=members["files"]
pack=document("compact")
assert pack["manifest_sha256"]==sources["members"]["sha256"]
assert pack["lock_sha256"]=="5d7be84b8ee54252e8aa93a4e19cfd79e05b283ea47daf91a3fca4028bf663f7"
root=sources["compact"]["ref"].rsplit("/",1)[0]
all_articles=set()
per_arm={}
for cell,meta in zip(technical["cells"],pack["native_members"],strict=True):
    arm=cell["arm"]; seed=cell["seed"]; number=cell["index"]
    folder="W2-SMALL-R1-C-R2" if number==11 else "W2-SMALL-R1-C"
    native=f"qrkd/artifacts/{folder}/escrow/seed-{seed}/{arm}/"
    a=checked(f"{root}/completions/pair-{number:02}/{arm}.json",cell["complete_sha256"])
    assert a["arm"]==arm and a["seed"]==seed and a["article_sha256"]==meta["article_sha256"]
    assert (a["scientific_updates"],a["owned_training_targets"],a["owned_development_targets"],a["relation_occurrences"],a["coefficient"])==(127,32976,118080,507 if arm!="ordinary_kd" else 0,.025 if arm!="ordinary_kd" else 0)
    files={"complete.json":cell["complete_sha256"],"endpoint-0127.json":cell["endpoint_sha256"]}
    files.update({f"dev-step-0127/article-{i:02}.json":h for i,h in enumerate(a["article_sha256"])})
    for name,digest in files.items():
        e=inventory[native+name]
        assert e["sha256"]==digest and e["bytes"]>0
        if name.startswith("dev-step"):
            all_articles.add(native+name)
    per_arm[f"{number}/{seed}/{arm}"]={"max_update_allocated_bytes":a["max_update_allocated_bytes"],"max_update_reserved_bytes":a["max_update_reserved_bytes"],"complete_sha256":cell["complete_sha256"],"arm_wall_s":a["arm_wall_s"]}
assert len(all_articles)==616
r=json.loads((here/"CONFIRMATION_REVIEW.json").read_bytes())
judgment={"reviewer_id":r["reviewer_id"],"target":"W2-SMALL-R1-C","decision":"accept_complete_independent_confirmation","scientific_receipt_sha256":hashlib.sha256((here/"CONFIRMATION_REVIEW.json").read_bytes()).hexdigest(),"conditions":["Registered 11 fresh seed pairs only, 28 fixed WikiText-2 development articles and one fitting tape. Separate 8-pair variance pilot excluded.","The 95% interval includes zero and excludes benefits at least as large as the original paper-sized .00132924355, revised-context .00296766489, and .02 practical benchmarks. Smaller benefits and harms remain compatible with this conditional comparison.","Registered conditional Gaussian comparison does not advance. The observed variation across articles is an auxiliary sensitivity conditional on the eleven trained pairs."],"input_manifest_sha256":sources["members"]["sha256"],"complete_native_arms_rehashed":22,"distinct_native_article_digests_and_paths_reconciled":len(all_articles),"article_ledger_scope":"Original bytes were hashed on the peer before any score read. This local verifier checked each of the 616 native names, lengths and SHA-256 entries in the original-member ledger against the independent Git-byte hash of its full arm completion, the technical union and corresponding compact.","arm_receipt_resources":per_arm}
(here/"CONFIRMATION_SIGNATURE.json").write_bytes((json.dumps(judgment,indent=2)+"\n").encode())
print(judgment["scientific_receipt_sha256"])
