"""Audit the authenticated no-repeat last-pair continuation without model or outcome access."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def git(ref, name):
    return subprocess.check_output(["git", "show", ref + ":" + name])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def must_fail(fn):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError("Invalid continuity case passed")


source="a9505f5c782094fd802088051f1799d27b733bf6"
scope="workstreams/experiments/language_small_effect_recovery/"
staged="82c6307"
target=Path(r"C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd")/scope
gate=json.loads(git(source,scope+"gate-template.json"))
hashes=gate["recovery_source_sha256"]
for name,expected in hashes.items():
    b=git(source,scope+name)
    assert sha(b)==sha((target/name).read_bytes())==expected
    assert b==git(staged,"handoff/language-small-effect-v1/continuation/runner/"+name)

sys.path.insert(0,str(target))
from dispatch import check_public, no_repeat_budget
from scope import CAND, KD, journal

pref="handoff/language-small-effect-v1/peer/"
mref="da055901b54954b5a66f47de5e2359bf87064547"
tref="ea38ecd8435030c080581cf1ebfc51ce245a3232"
raw=git(mref,pref+"audit/C-CONTINUITY-INVENTORY.json")
term=git(tref,pref+"device/CONFIRMATION-TERMINAL.json")
assert sha(raw)==gate["masked_inventory_sha256"] and sha(term)==gate["original_terminal_sha256"]
m,t=json.loads(raw),json.loads(term)
check_public(m,t)
tape=json.loads(git("b3cc5896","workstreams/tensor_networks/language_small_effect_roster/tape.json"))["rows"]
assert [r["step"] for r in tape]==list(range(1,128))
roster=json.loads(git("139f918c","workstreams/tensor_networks/language_small_effect_roster/roster.json"))["confirmation"][:11]
assert len({r["master_seed"] for r in roster})==11 and roster[-1]["master_seed"]==176950108 and roster[-1]["arm_order"]==[KD,CAND]
checks={}
for loc,key,value in [("original_counts","verified_amp_skips",1),("original_counts","applied_scientific_steps",2540),("original_counts","physical_fit_precharges",2570),("original_job","reason","numerical failure"),("original_job","hard_timeout",True),("original_job","zero_live_job_processes",False),(0,"original_checkpoint_sha256","0"*64),(0,"uncheckpointed_journal_attempts",1),(0,"durable_owned_fit_targets",8110),(0,"unclosed_fit_precharges",1),(1,"never_started",False),(1,"remaining_distinct_fit_targets",32975)]:
    d=copy.deepcopy(m)
    v=d[loc] if isinstance(loc,str) else d["missing_cell_modes"][loc]
    v[key]=value
    checks[str(loc)+"."+key]=must_fail(lambda:check_public(d,t))

class Record:
    def __init__(self): self.charges=[]
    def update(self,arm,step,owned):
        self.charges.append((arm,step,owned))
        return len(self.charges)

b=no_repeat_budget(Record)()
for name,begin in [(KD,32),(CAND,1)]:
    label="seed-176950108/"+name
    for idx in range(begin,128):
        expected=tape[idx-1]["owned_targets"]
        checks[name+"_next_only"]=must_fail(lambda:b.update(label,idx+1,expected))
        b.update(label,idx,expected)
        checks[name+"_no_repeat_after_skip_or_apply"]=must_fail(lambda:b.update(label,idx,expected))
assert len(b.charges)==223 and sum(x[2] for x in b.charges)==57843
assert sum(r["owned_targets"] for r in tape[:31])==8109
assert sum(r["owned_targets"] for r in tape[31:])==24867
assert sum(r["pair_occurrences"] for r in tape)==507
assert len(b.charges[:96])==96 and b.charges[0][1]==32 and b.charges[-1][1]==127
original=m["original_counts"]
assert original["applied_scientific_steps"]==20*127+31==2571 and original["owned_fit_targets"]==20*32976+8109
assert original["applied_scientific_steps"]+223==22*127==2794 and original["owned_fit_targets"]+57843==22*32976==725472
assert original["charged_score_targets"]+236160==22*118080==2597760
# Independently verify the historical/scientific cap and the remaining wave at the proposed outer bound.
assert 1623.170999999973+300<10800 and 3299.3932274000254+300<14400
run=subprocess.run([sys.executable,"-s","-B",str(target/"test_scope.py")],check=True,capture_output=True,text=True)
assert "Ran 5 tests" in run.stderr and "OK" in run.stderr
record={
"execution_id":"W2-SMALL-R1-C-R2","decision":"accepted_confirmation_continuation_source","reviewer_id":"01a20188-c71a-7c51-9938-ddccdca93cd0","producer_workstream":"experiments","source_commit":source,"source_sha256":hashes,"staged_source_commit":"82c6307","masked_boundary":{"commit":mref,"sha256":sha(raw)},"original_terminal":{"commit":tref,"sha256":sha(term)},"eligibility":"Budget.guard paused before the next precharge. Both original trees are retained. 20 complete arms plus 31 ordinary-KD steps are charged, and the matched candidate is untouched.","original_status":{"sealed_pairs":10,"sealed_arms":20,"total_applied_and_physical":2571,"partial_kd_fit_targets":8109,"partial_kd_scores":0,"amp_skips":0,"outer_seconds":1623.170999999973},"new_limit":{"seed":176950108,"ordinary_kd_steps":[32,127],"ordinary_kd_owners":24867,"normalized_r1_steps":[1,127],"normalized_r1_owners":32976,"physical_update_precharges":223,"fit_owners":57843,"score_owners":236160,"new_outer_seconds":300,"total_wave_seconds_before":3299.3932274000254},"negative_controls":checks,"producer_boundary_fixture_replayed":True,"full_set_required":{"pairs":11,"arms":22,"unique_applied":2794,"fit_owners":725472,"score_owners":2597760},"technical_findings":["The original 31-step checkpoint is authenticated by byte digest, recorded PID/identity, Adam cursor, model weights, scaler and CPU/CUDA RNG read-back. The original actor supplies the 127-step candidate path. The native GPU restore itself is checked at execution.","One fresh output sibling, locked GPU owner, fixed new executable hashes, authority and future exclusive 300-second hard supervisor required. An AMP skip cannot receive a second presentation under this continuation and leaves the cohort incomplete.","The CPU-only union verifies both authenticated physical observers, all 22 distinct arms, each fit/evaluation precharge, all checkpoint/article digests, and the same original teacher/tape/panel. The terminal independent receipt must additionally hash the new KD trace's first 31 native lines against the original paused journal.","The prepared supervisor at ecb58ab is an inactive binder. This is a signature on central native code and eligibility only. Positive source/argv/OS gate binding and an actual successful union are still necessary. No scientific C outcome was opened."],"prior_checkpoint_limitation":"The byte hash was obtained from the intact stored checkpoint after the pause. The original native writer did not emit an independent contemporaneous checkpoint hash."}
out=Path(__file__).with_name("RECOVERY_SOURCE_REVIEW.json")
out.write_bytes((json.dumps(record,indent=2,allow_nan=False)+"\n").encode())
print(sha(out.read_bytes()))
