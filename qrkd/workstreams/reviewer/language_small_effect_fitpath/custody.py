"""Verify all native fit journal commitments without opening any native development receipt values."""
import hashlib
import json
from pathlib import Path
import subprocess

MEMBERS="b669b8441fca32857d9ead68f3f023ccb3d781ce"
PREFIX="handoff/language-small-effect-v1/peer/audit/postlock-confirmation-union"
AVAIL="03c2b0659419397036a090607e4dafc0df1ece1b"
ROSTER="139f918c2803b6510c646f822b76e91fe64e1165"
TAPE="b3cc5896b61f8dad9f858114f33913a61c7d39c5"

def blob(ref,path):
    return subprocess.check_output(["git","show",ref+":"+path])
def digest(bytes_):
    return hashlib.sha256(bytes_).hexdigest()
def load(ref,path,known=None):
    b=blob(ref,path)
    if known is not None and digest(b)!=known:
        raise ValueError(f"Git content mismatch: {path}")
    return json.loads(b)

def inventory():
    roles=load(ROSTER,"workstreams/tensor_networks/language_small_effect_roster/roster.json","a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0")["confirmation"][:11]
    tape=load(TAPE,"workstreams/tensor_networks/language_small_effect_roster/tape.json","c3050b6a7bcb9aef5387f56fedc25e0561d389dd810d3af120955e19d2751e84")["rows"]
    custody=load(AVAIL,"handoff/language-small-effect-v1/peer/device/fitpath/AVAILABILITY.json")
    bundle=load(MEMBERS,PREFIX+"/confirmation-members.json","674fe048531f0665568cd4191aed0023c9437eeb94a1d872288fdf0066af1c19")
    manifest=bundle["files"]
    assert custody["verified_journals"]==22 and custody["original_first_job_cells"]==20 and custody["recovered_final_cells"]==2
    assert all(x==0 for x in custody["scope_accounting"].values())
    originals={}
    for j in custody["journals"]:
        i=j["pair"]; arm=j["arm"]; seed=roles[i-1]["master_seed"]
        complete_path=j["locator"].removesuffix("/fit-attempts.jsonl")+"/complete.json"
        complete_sha=manifest[complete_path]["sha256"]
        cell=load(MEMBERS,f"{PREFIX}/completions/pair-{i:02}/{arm}.json",complete_sha)
        assert cell["seed"]==seed and cell["arm"]==arm and cell["scientific_updates"]==cell["physical_attempts"]==127 and cell["verified_amp_skips"]==0
        assert cell["owned_training_targets"]==cell["physical_training_target_presentations"]==32976
        assert cell["coefficient"]==(.025 if arm=="row_l2_sparse_r1" else 0)
        assert j["fit_attempts_sha256"]==cell["fit_attempts_sha256"]
        assert j["stage"]==("recovery" if i==11 else "first_job")
        assert (seed,arm) not in originals
        originals[seed,arm]={"journal_sha256":j["fit_attempts_sha256"],"authenticated_closing_receipt_sha256":complete_sha,"initialization_sha256":cell["initialization_sha256"],"teacher_sha256":cell["teacher_sha256"],"tape_sha256":cell["fit_tape_sha256"],"stage":j["stage"]}
    for seed in [r["master_seed"] for r in roles]:
        for field in ["initialization_sha256","teacher_sha256","tape_sha256"]:
            assert originals[(seed,"ordinary_kd")][field]==originals[(seed,"row_l2_sparse_r1")][field]
    pref=custody["recovered_prefix"]
    assert pref["byte_identical"] is True and pref["registered_original_records"]==31 and pref["registered_remaining_records"]==96
    assert originals[(176950108,"ordinary_kd")]["journal_sha256"]==pref["whole_recovered_journal_sha256"]=="d826c6de5db9cb854234bf077b969bf7b6cd124ebc3cfa42e7ff715187f2b193"
    assert bundle["original_prefix_sha256"]=="3c9058e941c079186155a9042a811409614a8ab064c564a66339e5b27ce3033b"
    assert pref["native_prefix_bytes"]==35334 and pref["original_and_recovered_first_31_sha256"]==bundle["original_prefix_sha256"]
    return [r["master_seed"] for r in roles],originals,[x["owned_targets"] for x in tape]

if __name__=="__main__":
    seeds,native,owners=inventory()
    out={"source_verifier":"CPU2 availability metadata tied to source Git SHA and accepted physical member ledger","availability_source":AVAIL,"original_member_inventory":MEMBERS,"target":"W2-SMALL-R1-C-FITPATH","native_journals":{"%s/%s"%k:v for k,v in native.items()},"steps_per_arm":len(owners),"target_presentations_per_arm":sum(owners),"seeds":seeds}
    Path(__file__).with_name("ORIGINAL_JOURNALS.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
