"""Bridge a successful native masked union to the original arm reducer and two outer Job clocks."""
from hashlib import sha256
import json
import math

KD, CAND = "ordinary_kd", "row_l2_sparse_r1"
LAST = 176950108
PREFIX_SHA = "3c9058e941c079186155a9042a811409614a8ab064c564a66339e5b27ce3033b"
OLD_OUTER = "1c55f26cc821f8e7fe624524046c96e2cc9d1ad6f5f24fd1b96cc0501d6a0ee0"
OLD_INDEX = "e9c7dbfc5667748cccad0e71412825ec2bcb00ef23eed327c0251dd428a9aff7"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical_digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def get(path, checksum):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == checksum, "Archived bytes differ")
    return json.loads(raw)


def check_prefix(original, recovery, expected=PREFIX_SHA):
    relative = f"escrow/seed-{LAST}/{KD}/fit-attempts.jsonl"
    prefix = (original / relative).read_bytes()
    require(sha256(prefix).hexdigest() == expected, "Preserved original 31-row prefix differs")
    final = (recovery / relative).read_bytes()
    old_rows = prefix.splitlines(keepends=True)
    rows = final.splitlines(keepends=True)
    require(len(old_rows) == 31 and len(rows) == 127 and rows[:31] == old_rows,
            "Recovered fitting journal did not preserve the exact original bytes once")
    logical = [json.loads(row)["logical_step"] for row in rows]
    require(logical == list(range(1,128)), "Recovered seed repeats or omits a logical update")
    return {"original_prefix_sha256":expected,"original_prefix_updates":31,"original_prefix_owners":8109,
            "new_kd_updates":96,"new_kd_owners":24867,"reconstructed_kd_updates":len(rows)}


def masked_sources(native, original, recovery, rows, gate, gate_sha, old_outer, new_outer,
                   new_outer_sha, original_terminal, new_status_sha):
    """No endpoint value is decoded. Run only on read-only escrow with authenticated source pins."""
    require(canonical_digest(rows) == "1a8ca2cbacca9c3b87b532a7f6de03354e3f59e4931ffa875396810e0f0e831c",
            "The frozen 11-seed prefix or its source streams changed")
    require(len(rows) == 11 and [r["index"] for r in rows] == list(range(1,12))
            and rows[-1]["master_seed"] == LAST and rows[-1]["arm_order"] == [KD,CAND]
            and len({r["master_seed"] for r in rows}) == 11, "Incorrect confirmation cohort")
    require(gate["original_closing_index_sha256"] == OLD_INDEX, "Wrong original ten-pair index")
    # Native union hashes all checkpoints and all 616 sidecars before returning.
    audit = native.terminal_union(original=original, recovery=recovery, old_outer=old_outer,
            new_outer=new_outer, new_outer_sha=new_outer_sha, original_terminal=original_terminal,
            rows=rows, gate=gate, gate_sha=gate_sha)
    check_prefix(original,recovery,PREFIX_SHA)
    cells=audit["cells"]
    keys = [(row["master_seed"], arm) for row in rows for arm in row["arm_order"]]
    require(len(cells)==22 and [(c["seed"],c["arm"]) for c in cells] == keys,
            "Masked receipt lacks the complete locked arm order")
    prior=get(original/"public-status.json",gate["original_public_status_sha256"])
    final=get(recovery/"public-status.json",new_status_sha)
    require(prior["status"]=="paused_partial" and prior["pairs_closed"]==10 and prior["arms_closed"]==20
            and prior["cohort_commitment_sha256"]==OLD_INDEX and final["status"]=="complete"
            and final["seal_sha256"]==cells[-1]["seal_sha256"]==cells[-2]["seal_sha256"],
            "Native status and closing commitments disagree")
    first=get(old_outer,OLD_OUTER)
    second=get(new_outer,new_outer_sha)
    walls=[first["elapsed_process_s"],second["elapsed_process_s"]]
    require(OLD_OUTER!=new_outer_sha and walls==[audit["first_job_wall_s"],audit["recovery_job_wall_s"]]
            and math.fsum(walls)==audit["both_jobs_wall_s"], "Physical clocks disagree")
    jobs=[{"allocation_id":name,"outer_sha256":digest,"outer_wall_s":wall}
          for name,digest,wall in zip(("W2-SMALL-R1-C","W2-SMALL-R1-C-R2"),(OLD_OUTER,new_outer_sha),walls,strict=True)]
    # The second process wrote a seal for its single pair; it has no native cohort index.
    # Preserve its distinct on-disk type next to the compatibility digest array.
    return {"cells":cells,"jobs":jobs,"source_status_sha256":[gate["original_public_status_sha256"],new_status_sha],
            "closing_index_sha256":[OLD_INDEX,final["seal_sha256"]],
            "closing_receipt_types":["ten_pair_closing_index","last_pair_seal"]}


def compact_after_closure(native, compact, reducer, original, recovery, roster, articles, gate, gate_sha,
                         old_outer, new_outer, new_outer_sha, original_terminal, new_status_sha):
    """For the post-closure custodian only. Preserve original 11-seed compact/inference input shape."""
    rows = roster["confirmation"][:11]
    require(set(r["master_seed"] for r in rows).isdisjoint(r["master_seed"] for r in roster["pilot"]),
            "Pilot contamination")
    checked=masked_sources(native,original,recovery,rows,gate,gate_sha,old_outer,new_outer,new_outer_sha,
                           original_terminal,new_status_sha)
    require(canonical_digest(articles)=="0fac6b1f4c4cc6367418d980629462a4ec69052ccd8aebaf29ccdfd373c3ca4a",
            "Frozen 28-article owner identities differ")
    pairs=[]
    members=[]
    for index,row in enumerate(rows):
        pair_dir=(original if index<10 else recovery)/"escrow"/f"seed-{row['master_seed']}"
        two=checked["cells"][2*index:2*index+2]
        require(two[0]["seal_sha256"]==two[1]["seal_sha256"],"Two arm receipts do not share their pair seal")
        seal=get(pair_dir/"seal.json",two[0]["seal_sha256"])
        arms={}
        for cell in two:
            arm=cell["arm"]
            value=compact.compact_arm(pair_dir/arm,arm,seal,articles)
            require(value["complete_sha256"]==cell["complete_sha256"] and value["endpoint_sha256"]==cell["endpoint_sha256"],
                    "Recomposed arm disagrees with masked closure")
            meta=get(pair_dir/arm/"complete.json",cell["complete_sha256"])
            require(len(meta["article_sha256"]) == 28, "Article hash count differs")
            members.append({**cell,"article_sha256":meta["article_sha256"]})
            arms[arm]=value
        pairs.append({"master_seed":row["master_seed"],"index":row["index"],"arm_order":row["arm_order"],
                      "initialization_sha256":seal["initialization_sha256"],"teacher_sha256":seal["teacher_sha256"],
                      "seal_sha256":two[0]["seal_sha256"],"arms":arms})
    pack={k:v for k,v in checked.items() if k!="cells"}
    pack.update(stage="confirmation",roster_sha256=reducer.ROSTER,owner_reference_sha256=reducer.REFERENCE,
                tape_sha256=reducer.TAPE,pairs=pairs,native_members=members,
                lock_sha256="5d7be84b8ee54252e8aa93a4e19cfd79e05b283ea47daf91a3fca4028bf663f7")
    reducer.validate_pack(pack,"confirmation",roster,articles,11)
    ledger=reducer.resource_ledger([pack])["by_stage"]["confirmation"]
    require([ledger[k] for k in ("completed_arms","applied_updates","scientific_training_targets",
            "completed_arm_physical_attempts","completed_arm_physical_training_target_presentations",
            "development_targets","distinct_outer_jobs")]==[22,2794,725472,2794,725472,2597760,2],
            "Scientific ledger or two physical charges disagree")
    return pack
