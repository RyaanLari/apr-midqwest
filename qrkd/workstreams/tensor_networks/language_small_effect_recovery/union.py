"""Score-blind metadata union for the ten original sealed pairs and the final locked pair."""
import hashlib
import json
from pathlib import Path
from scope import check, DEV, GATE, LOCK


def raw_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bound(path,expected):
    raw=path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==expected,"Original JSON member differs: "+path.name)
    return json.loads(raw)


def terminal_union(*, original, recovery, original_terminal, original_terminal_sha, rows,
                   old_index_sha, new_terminal, new_terminal_sha, new_gate_sha, old_wall, new_wall):
    """Produce one unique receipt locator per arm. Keep both physical observers and cost debits external."""
    prior=bound(original_terminal,original_terminal_sha)
    final=bound(new_terminal,new_terminal_sha)
    check(prior["status"]=="incomplete" and prior["pairs_completed"]==10 and prior["arms_completed"]==20
          and prior["exit_code"]==1 and prior["job_active_processes_at_exit"]==0 and
          old_wall==prior["elapsed_process_s"] and old_wall>0,"Wrong first-Job terminal")
    check(final["recovery_gate_sha256"]==new_gate_sha and final["original_gate_sha256"]==GATE and
          final["decision_lock_sha256"]==LOCK and final["status"]=="complete" and
          final["original_terminal_sha256"]==original_terminal_sha and
          len(rows)==11 and final["seed"]==rows[-1]["master_seed"] and
          final["arms_completed"]==2 and final["new_wall_s"]==new_wall and new_wall>0,
          "Incomplete or unlinked recovery terminal")
    old_index=bound(original/"escrow"/"closing-index.json",old_index_sha)
    check(len(old_index)==10,"Expected ten sealed original pairs")
    entries=[(original/"escrow",a) for a in old_index]
    entries.append((recovery,{"seed":final["seed"],"index":11,"seal_sha256":final["seal_sha256"]}))
    cells=[]
    initials=set()
    for (directory,entry),ref in zip(entries,rows,strict=True):
        seed=ref["master_seed"]; idx=ref["index"]
        check((entry["seed"],entry["index"])==(seed,idx),"Different original seed, prefix or order")
        pair=directory/f"seed-{seed}"
        seal=bound(pair/"seal.json",entry["seal_sha256"])
        check((seal["seed"],seal["index"],seal["arm_order"])==(seed,idx,ref["arm_order"]) and
              seal["initialization_sha256"] not in initials,"Changed pair or repeated initialization")
        initials.add(seal["initialization_sha256"])
        check(raw_hash(pair/"initial-state.json")==seal["paired_initial_state_sha256"],"Changed pair state")
        for arm in ref["arm_order"]:
            complete=bound(pair/arm/"complete.json",seal["arm_complete_sha256"][arm])
            check((complete["seed"],complete["arm"],complete["scientific_updates"],
                   complete["owned_training_targets"],complete["owned_development_targets"])==
                  (seed,arm,127,32976,DEV) and complete["initialization_sha256"]==seal["initialization_sha256"]
                  and complete["teacher_sha256"]==seal["teacher_sha256"],"Cell dose or identity mismatch")
            check(raw_hash(pair/arm/"endpoint-0127.json")==complete["endpoint_sha256"] and
                  len(complete["article_sha256"])==28 and all(raw_hash(pair/arm/"dev-step-0127"/
                  f"article-{i:02d}.json")==digest for i,digest in enumerate(complete["article_sha256"])),
                  "Endpoint or article seal broken")
            cells.append({"stage":"first_job" if idx<11 else "recovery","seed":seed,
                "arm":arm,"index":idx,"seal_sha256":entry["seal_sha256"],
                "complete_sha256":seal["arm_complete_sha256"][arm],"endpoint_sha256":complete["endpoint_sha256"]})
    check(len({(x["seed"],x["arm"]) for x in cells})==22,"Wrong number of distinct endpoints")
    return {"distinct_final_arms":22,"distinct_final_pairs":11,"final_scientific_updates":2794,
            "fit_owners":725472,"development_owners":2597760,"first_job_wall_s":old_wall,
            "recovery_job_wall_s":new_wall,"both_jobs_wall_s":old_wall+new_wall,"cells":cells}
