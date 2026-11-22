"""Post-lock pilot description only, from the original sidecar-preserving compact export."""
from fractions import Fraction
import hashlib
import json
import math
import statistics
import subprocess

REF="a5b959a64123d3cccdf5e2bd74ed76523183980c"
ROOT="handoff/language-small-effect-v1/"
DIR=ROOT+"peer/audit/postlock-pilot/"


def file(ref,path):
    raw=subprocess.check_output(["git","show",ref+":"+path])
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def main():
    lock,lock_sha=file(REF,ROOT+"postlock/LOCK.json")
    assert lock["status"]=="confirmation_count_locked" and lock["confirmation_n"]==11
    ref,path=lock["decision_ref"].split(":",1)
    central,central_sha=file(ref,path)
    assert central_sha==lock["decision_sha256"] and central["n"]==11
    dec,dec_sha=file("76ac6e1dc53ee7646d4b2f381d3a2bed4fa271c3","workstreams/reviewer/language_small_effect/PILOT_DECISION.json")
    assert central["independent_sd_cost_review_sha256"]==dec_sha and central["status"]=="locked_feasible"
    p,p_sha=file(REF,DIR+"pilot-pack.json")
    assert p_sha=="d16a06d92273b351e565a2b344241aad55bcb919813b730f6dd97cebf24ff40b"
    members,m_sha=file(REF,DIR+"pilot-members.json")
    status,status_sha=file(REF,DIR+"public-status.json")
    job,job_sha=file(REF,DIR+"observer.json")
    assert p["stage"]=="pilot" and p["lock_sha256"]==lock_sha and p["source_status_sha256"]==[status_sha]
    assert members["compact_sha256"]==p_sha and members["manifest_sha256"]==p["manifest_sha256"]
    assert members["decision_lock_sha256"]==lock_sha and len(members["checked_members"])==members["native_member_count"]==498
    hashes={r["path"]:r["sha256"] for r in members["checked_members"]}
    assert len(hashes)==498 and all(row["bytes"]>0 for row in members["checked_members"])
    assert hashes["W2-SMALL-R1-P8/public-status.json"]==status_sha and hashes["W2-SMALL-R1-P8-supervisor/observer.json"]==job_sha
    assert p["jobs"]==[{"allocation_id":"W2-SMALL-R1-P8-single-native-Job","outer_sha256":job_sha,
                       "outer_wall_s":job["elapsed_process_s"]}]
    assert job["elapsed_process_s"]==dec["all_pilot_gpu_wall_s"] and job["exit_code"]==job["job_active_processes_at_exit"]==0
    assert not job["hard_timeout"] and job["scientific_updates_sealed"]==2032 and job["checkpoints_retained"]==16
    assert status["status"]=="complete" and status["pid"]==job["native_pid"] and status["pairs_completed"]==8
    roster,_=file("139f918c2803b6510c646f822b76e91fe64e1165","workstreams/tensor_networks/language_small_effect_roster/roster.json")
    ref,_=file("9703dbfe1cd110441d2585f0d41e611c2a641da6","workstreams/quantum_extensions/language_small_effect_blinding/reference.json")
    assert not {r["master_seed"] for r in roster["pilot"]}&set(lock["confirmation_seeds"])
    assert p["tape_sha256"]==ref["tape"]==roster["fixed_tape_sha256"] and p["owner_reference_sha256"]=="0572461a498bf63319b73dbccc7898cf98ad1c932f5e92c85a4fc8c7bb0efdcf"
    articles=ref["articles"]
    counts=[r["owned"] for r in articles]
    initials=set();rows=[];arms={"ordinary_kd":[],"row_l2_sparse_r1":[]};presentations=0;edges=0;attempts=0
    for orig,spec,seal in zip(p["pairs"],roster["pilot"],status["pairs"],strict=True):
        seed=spec["master_seed"]
        assert seed==orig["master_seed"]==seal["seed"] and orig["index"]==spec["index"] and orig["arm_order"]==spec["arm_order"]
        base="W2-SMALL-R1-P8/escrow/seed-"+str(seed)+"/"
        assert orig["seal_sha256"]==seal["seal_sha256"]==hashes[base+"seal.json"]
        assert orig["initialization_sha256"] not in initials
        initials.add(orig["initialization_sha256"])
        for arm in spec["arm_order"]:
            chunk=orig["arms"][arm]
            q=next(q for q in status["sealed_arms"] if q["seed"]==seed and q["arm"]==arm)
            assert q["scientific_updates"]==127 and q["owned_training_targets"]==32976 and q["owned_development_targets"]==118080
            assert q["initialization_sha256"]==orig["initialization_sha256"] and q["teacher_sha256"]==orig["teacher_sha256"]
            assert q["physical_attempts"]==127+q["verified_amp_skips"]==chunk["physical_attempts"]
            assert q["physical_training_target_presentations"]==chunk["physical_training_target_presentations"]
            assert q["relation_occurrences"]==(507 if arm=="row_l2_sparse_r1" else 0)
            attempts+=q["physical_attempts"];presentations+=q["physical_training_target_presentations"];edges+=q["relation_occurrences"]
            assert hashes[base+arm+"/complete.json"]==chunk["complete_sha256"]
            assert hashes[base+arm+"/endpoint-0127.json"]==q["endpoint_sha256"]==chunk["endpoint_sha256"]
            assert all(base+arm+f"/dev-step-0127/article-{i:02d}.json" in hashes for i in range(28))
            numbers=chunk["article_nll_sums"]
            assert len(numbers)==28 and all(isinstance(x,float) and math.isfinite(x) and x>=0 for x in numbers)
            arms[arm].append(list(map(Fraction.from_float,numbers)))
        rows.append([y-x for x,y in zip(arms["ordinary_kd"][-1],arms["row_l2_sparse_r1"][-1],strict=True)])
    assert attempts==status["physical_attempts_precharged"] and status["development_targets_precharged"]==16*118080
    def panel(indices):
        denom=sum(counts[k] for k in indices)
        ds=[sum(row[k] for k in indices)/denom for row in rows]
        mean=sum(ds)/len(ds)
        var=sum((x-y)**2 for i,x in enumerate(ds) for y in ds[:i])/(8*7)
        assert var==sum((d-mean)**2 for d in ds)/7
        omit={articles[k]["id"]:float(sum(sum(r[j] for j in indices if j!=k) for r in rows)/
                                      (8*(denom-counts[k]))) for k in indices}
        return {"n_seeds":8,"n_articles":len(indices),"owned_per_arm":denom,"paired_mean_nats":float(mean),
                "paired_geometric_ppl_ratio":math.exp(float(mean)),"sample_sd_blinded_recipe":math.sqrt(float(var)),
                "descriptive_sd_single_round":statistics.stdev(ds),"lower_seed_count":sum(d<0 for d in ds),
                "higher_seed_count":sum(d>0 for d in ds),"seed_differences":[float(d) for d in ds],
                "article_loo":omit,"article_loo_range":[min(omit.values()),max(omit.values())],
                "mean_arm_nll":{a:float(sum(sum(r[j] for j in indices) for r in matrix)/(8*denom)) for a,matrix in arms.items()}}
    all28=panel(list(range(28))); fixed26=panel([i for i,r in enumerate(articles) if r["id"] not in ("wikitext2:dev:row3141","wikitext2:dev:row3266")])
    assert all28["owned_per_arm"]==118080 and fixed26["owned_per_arm"]==115741
    assert all28["sample_sd_blinded_recipe"]==dec["pilot_sample_sd_nats"]
    return {"scope":"Post-lock historical pilot description; no confirmation scores read or combined.",
            "pilot_sha256":p_sha,"postlock_members_sha256":m_sha,"outer_sha256":job_sha,"native_status_sha256":status_sha,
            "lock_sha256":central_sha,"independent_decision_sha256":dec_sha,"member_bindings":len(hashes),
            "physical_gpu_seconds":job["elapsed_process_s"],"physical_attempts":attempts,"scientific_updates":2032,
            "physical_fit_target_presentations":presentations,"scientific_training_targets":16*32976,
            "validation_target_presentations":16*118080,"relation_occurrences":edges,"primary28":all28,"fixed26":fixed26}


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
