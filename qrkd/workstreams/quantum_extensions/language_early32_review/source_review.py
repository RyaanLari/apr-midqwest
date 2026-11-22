"""Independent source reassembly for the short-horizon actor, with original tape and fabricated edge failures."""
import ast
from hashlib import sha256
import json
from types import SimpleNamespace

from analysis import canonical,reference
from roster_review import NEW,OLD,ARMS,audit,git

ACTOR="bfe9e72df02dcbb9574866bef6375e5ab67f2b49"
PREFIX=ACTOR+":workstreams/experiments/language_early32/"
PARENT=ACTOR+":workstreams/experiments/language_small_effect/"
REMOTE="922abc57bd367524aea72de9bb1b65f434ee5e1f:handoff/"
REG="00c72ae05bcf9bf5bc69d4fc08ae3516a2c03fd9:research/protocols/W2-EARLY32-registration.json"
HASH=lambda b: sha256(b).hexdigest()
def raw(ref):
    return git("show",ref)

def function(text,name):
    return next(ast.get_source_segment(text,z) for z in ast.parse(text).body if isinstance(z,ast.FunctionDef) and z.name==name)

def reject(action):
    try: action()
    except ValueError: return
    raise AssertionError("A deliberately invalid input was accepted")

def review():
    files={f:raw(PREFIX+f) for f in ("run.py","early_contract.py","fit32.py")}
    source={name:HASH(b) for name,b in files.items()}
    template=json.loads(raw(PREFIX+"gate-template.json"))
    assert source==template["source_sha256"]
    env={"__name__":"registered_contract"}
    exec(compile(files["early_contract.py"],"early_contract.py","exec"),env)
    assert {f:HASH(raw(PARENT+f)) for f in env["UPSTREAM"]}==env["UPSTREAM"]==template["original_actor_source_sha256"]
    assert HASH(raw(REG))==template["early_registration_sha256"]
    baseline=function(raw(PARENT+"fit.py").decode(),"train_and_score")
    candidate=function(files["fit32.py"].decode(),"train_and_score")
    assert candidate==baseline.replace('"endpoint-0127.json"','f"endpoint-{DOSE:04d}.json"').replace('"dev-step-0127"','f"dev-step-{DOSE:04d}"')
    assert env["LIMITS"]==template["limits"]==dict(max_utility_wall_s=600,reserve_drain_s=30,max_utility_updates=420,max_evaluation_targets=1416960)
    for p in range(33):
        for skips in range(4):
            assert env["capacity"](p,p+skips,skips)==(p<32)
    for p,attempts,skips in [(31,35,4),(32,35,0),(32,36,4),(33,33,0)]:
        reject(lambda:env["capacity"](p,attempts,skips))
    early=raw(NEW+"roster.json")
    assert HASH(early)==template["early_roster_sha256"]
    old=json.loads(raw(OLD+"roster.json"))
    rows=audit()["rows"]
    assert env["assert_roster"](rows,old)==rows
    reject(lambda:env["assert_roster"](rows[:5],old))
    reject(lambda:env["assert_roster"]([{**rows[0],"dropout_seed":float(rows[0]["dropout_seed"])},*rows[1:]],old))
    original=json.loads(raw(OLD+"tape.json"))["rows"]
    wit=[{k:r[k] for k in ("step","owned_targets","batch_sha256","relation_sha256","pair_occurrences")} for r in original]
    windows=[r["windows"] for r in original]
    batches=[[SimpleNamespace(owned=w["end"]-w["first_owned"]) for w in x] for x in windows]
    bundle=[None]*5+[batches,windows]
    assert env["assert_prefix"](canonical,bundle,wit)==reference()[0]
    reject(lambda:env["assert_prefix"](canonical,bundle,wit[:32]))
    reject(lambda:env["assert_prefix"](canonical,bundle,[*wit[:15],{**wit[15],"owned_targets":0},*wit[16:]]))
    paired_state=raw("67c1c6294d9a8a083f4df217519b4616b7feed3c:workstreams/tensor_networks/language_early32_roster/paired-state.json")
    info=json.loads(paired_state)
    assert [r["master_seed"] for r in info["rows"]]==[r["master_seed"] for r in rows]
    review={
        "execution_id":"W2-EARLY32","decision":"accepted_early32_source",
        "reviewer_id":"01a20189-12d0-75f3-a894-5fa9936f6738",
        "producer_commit":ACTOR,"source_sha256":source,"early_roster_sha256":HASH(early),
        "early_registration_sha256":HASH(raw(REG)),
        "accepted_prospective_science":"d2ad17daf72ca5fc0fb736cad3a3a1234e2425fc",
        "independent_roster":"874876e58b9045a0ccbf2e85cc8505d2c4844f8d",
        "complete_only_scientific_reader":"b47948bd4005b188ace4651c9276bf843e65cb04",
        "checks":["The native cold-fitter function source matches the signed P8/C body byte for byte after substituting the two step-indexed sidecar paths. The early constants, separately audited, enforce the smaller dose.",
            "The parent fitter rechecks native initialization seed and dropout seed, identical CPU/CUDA random state, student, empty AdamW and scaler in the two arms, then requires frozen teacher and distinct initializations across six pairs. The tiny CPU construction is an independent paired-RNG witness. Full-size identity remains an execution receipt.",
            "Original exact-route binds the deployed native comparative module, verifies contiguous row-normalized 32-bin encoder, .025 auxiliary coefficient, T=2, beta=.5, four ordered sparse relation pairs and matching CE/KD ownership. Both arms call the same native evaluate function.",
            "The runtime checks the complete historical tape first, then the exact 32-update prefix. Failed AMP applications retain the logical cursor and restore the stochastic stream. The physical cap of 35 per arm permits at most 3 skipped attempts before a successful 32-update endpoint. The fourth skip triggers a partial disposition.",
            "Original evaluate_articles emits step-0032 and the 28 native float64 article numerator/owner files. Native logs and score-bearing payloads remain on the device until 12 complete receipts (one cohort of six) are closed.",
            "Confirmed immutable source, roster and registration pins, tested every valid cursor/skips transition, rejected corrupted witness, incomplete roster, rounded 64-bit seed and invalid quotas. No model, live device or development score was used."],
        "original_evaluator_sha256":HASH(raw(REMOTE+"language-utility-v1/runner/run.py")),
        "tiny_state_witness_sha256":HASH(paired_state),
        "limits":env["LIMITS"],
        "scope":"Source approval for possible single externally supervised 600-second Job only. The grant, observed device, 384 applied updates, 336 article receipts, paired inference and actual cost require physical return."
    }
    return review

if __name__=="__main__":
    print(json.dumps(review(),indent=2))
