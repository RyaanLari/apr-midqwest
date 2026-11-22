"""Release only complete native Early32 results and reduce equally weighted seed pairs."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from early_contract import (ID,KD,L2,DOSE,TOKENS,EDGES,DEV,PAIRS,WALL,TAPE,FULL_TAPE,WITNESS,OWNERS,
                            LIMITS,capacity,digest,need,read,sha)
from run import REGISTRATION, ROSTER

PRIMARY=.0013292435495019404
CONTEXT=.0029676648878085438
CRITICAL_DF5=2.570581835636314
DROP={"wikitext2:dev:row3141","wikitext2:dev:row3266"}
FRESH_SEEDS=(1147509026,1052284897,1342834813,1282219695,629210664,765272615)
TEACHER="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"


def bound(path,h):
    need(sha(path)==h,"A retained native member differs from its original seal.")
    return read(path)


def journal(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def collect_attempts(raw,charges,witness,arm):
    need(len(raw)==len(charges),"An incomplete precharge or physical attempt is present.")
    step,skips,attempts,owned,physical,edges=0,0,0,0,0,0
    for row,charge in zip(raw,charges,strict=True):
        need(capacity(step,attempts,skips),"Additional update attempted after the exact native terminal.")
        expected=witness[step]
        observation=row["observation"]
        want_edges=expected["pair_occurrences"] if arm==L2 else 0
        need(row["arm_attempt"]==attempts+1 and row["logical_step"]==charge["logical_step"]==step+1
             and row["charged_attempt"]==charge["global_attempt"]
             and row["batch_sha256"]==expected["batch_sha256"]
             and row["reference_relation_sha256"]==expected["relation_sha256"]
             and row["owned_targets"]==charge["expected_owned_targets"]==expected["owned_targets"]
             and row["pair_occurrences"]==want_edges and observation["adam_step_before"]==step,
             "Native applied/precharged tape owner or causal semantic identity changed.")
        value=row["values"]
        need((value["relation"] is None)==(arm==KD),"Unexpected change to candidate/control semantic path.")
        if arm==L2:
            need(digest({k:value["relation"][k] for k in ("keys","pairs","triples")})==expected["relation_sha256"],
                 "Native row-L2 relation differs from the registered ordered causal occurrences.")
        attempts+=1
        physical+=row["owned_targets"]
        if observation["outcome"]=="applied":
            need(observation["optimizer_step_calls"]==1 and observation["adam_step_after"]==step+1
                 and not any(x[1] for x in observation["amp_found_inf"]),
                 "Applied attempt lacks an exact native optimizer and finite AMP record.")
            step+=1
            owned+=row["owned_targets"]
            edges+=want_edges
        else:
            need(observation["outcome"]=="amp_skip" and observation["optimizer_step_calls"]==0
                 and observation["adam_step_after"]==step and observation["rng_restored_after_skip"] is True
                 and any(x[1]>0 for x in observation["amp_found_inf"])
                 and observation["amp_after"]["scale"]==observation["amp_before"]["scale"]*
                     observation["amp_before"]["backoff_factor"],
                 "No-update attempt cannot be attributed to a verified native AMP retry.")
            skips+=1
    need(not capacity(step,attempts,skips) and owned==TOKENS and edges==(EDGES if arm==L2 else 0),
         "Exact applied 32-update scientific tuple did not close.")
    return attempts,physical,skips


def reduce_article(raw,definition,charge):
    x=raw["per_article"]
    need(raw["article_id"]==charge["doc_id"]==definition["document_id"]
         and raw["dev_ids_sha256"]==OWNERS and charge["logical_step"]==DOSE
         and x["valid_tokens"]==charge["owned_targets"]==definition["owned_targets"]
         and len(x["documents"])==1,
         "Wrong post-32 terminal article order, target ownership or denominator.")
    d=x["documents"][0]
    v,mirror=x["total_nll"],d["nll_sum"]
    need(type(v) in (float,int) and type(mirror) in (float,int)
         and math.isfinite(v) and math.isfinite(mirror) and v>=0 and mirror>=0
         and d["id"]==raw["article_id"] and d["owned_targets"]==x["valid_tokens"]
         and (v==mirror or math.nextafter(v,mirror)==mirror)
         and math.isclose(x["mean_nll"],v/x["valid_tokens"],rel_tol=1e-13),
         "Original flat binary64 NLL or its nested document mirror differs.")
    return {"article_id":raw["article_id"],"owned_targets":x["valid_tokens"],
            "owner_keys_sha256":x["owned_key_sha256"],"flat_nll_hex":float(v).hex()}


def collect(root,outer_path,outer_sha,roster_path,verify_checkpoints):
    gate=read(root/"gate.json")
    gate_sha=sha(root/"gate.json")
    identity=read(root/"identity.json")
    native=read(root/"public-status.json")
    outer=bound(outer_path,outer_sha)
    duration=outer["elapsed_process_s"]
    need(gate["status"]=="authorized" and gate["execution_id"]==ID
         and gate["early_registration_sha256"]==REGISTRATION and gate["early_roster_sha256"]==ROSTER
         and gate["limits"]==LIMITS and native["source_sha256"]==identity["source_sha256"]==gate["source_sha256"]
         and identity["gate_sha256"]==native["gate_sha256"]==outer["gate_sha256"]==gate_sha,
         "Original native scope or signed physical permit differs.")
    need(outer["packet"]==ID and outer["synthetic"] is False and outer["wall_cap_s"]==WALL
         and outer["exit_code"]==outer["active_at_exit"]==outer["job_active_processes_at_exit"]==0
         and outer["native_pid"]==native["pid"] and outer["matched_argv"] is True
         and not (outer["hard_timeout"] or outer["monitor_error"])
         and 0<native["native_whole_s"]<=duration<=WALL,"No clean closed original bounded Job.")
    need(native["status"]=="complete" and native["outcome_released"] is False
         and (native["pairs_closed"],native["arms_closed"],native["scientific_applied_updates_in_sealed_arms"],
              native["scientific_fit_targets_in_sealed_arms"],native["score_targets"])==(6,12,384,100380,1416960),
         "The original Job did not close the full six-pair cohort.")
    need(identity["fit_tape_sha256"]==TAPE and identity["original_full_fit_tape_sha256"]==FULL_TAPE
         and identity["development_ownership_sha256"]==OWNERS and identity["teacher_sha256"]==TEACHER,
         "Original same-tape, frozen teacher or fixed public-owner identity changed.")
    expected=read(root/"legacy-lu1-construction-plan.json")["development"]["articles"]
    witness=read(root/"fit-witness-prefix.json")
    tape=read(root/"fitting-prefix-ordered.json")
    rows=read(root/"locked-roster.json")
    need(rows==bound(roster_path,ROSTER)["rows"]
         and tuple(row["master_seed"] for row in rows)==FRESH_SEEDS,
         "Native cohort differs from the immutable complete early roster.")
    need(len(expected)==28 and sum(r["owned_targets"] for r in expected)==DEV and len(rows)==PAIRS
         and digest(witness)==WITNESS and digest(tape)==TAPE,"Expected official article set, roster or prefix changed.")
    histories=journal(root/"budget.jsonl")
    need(histories[0]["event"]=="launch" and histories[-1]["event"]=="exit" and histories[-1]["status"]=="complete"
         and all(m["gate_sha256"]==gate_sha for m in histories),"Incomplete native physical precharge and terminal ledger.")
    fits=[m for m in histories if m["event"]=="update_attempt"]
    evaluations=[m for m in histories if m["event"]=="evaluation_attempt"]
    need(len(fits)==native["physical_attempts"]<=LIMITS["max_utility_updates"]
         and [m["global_attempt"] for m in fits]==list(range(1,len(fits)+1))
         and len(evaluations)==12*28 and sum(m["owned_targets"] for m in evaluations)==1416960,
         "Whole original fit/score charges differ from the signed outer gate.")
    closed=bound(root/"escrow"/"closing-index.json",native["cohort_commitment_sha256"])
    need(len(closed)==len(rows)==PAIRS,"Incomplete sealed pair index.")
    collected=[]
    unique=set()
    for row,entry in zip(rows,closed,strict=True):
        seed=row["master_seed"]
        order=[KD,L2] if row["index"]%2 else [L2,KD]
        need((entry["index"],entry["seed"],row["arm_order"])==(row["index"],seed,order),
             "Prespecified pair order differs.")
        p=root/"escrow"/f"seed-{seed}"
        seal=bound(p/"seal.json",entry["seal_sha256"])
        init=bound(p/"initial-state.json",seal["paired_initial_state_sha256"])
        need(init["cold_start"] is True and init["optimizer_empty"] is True
             and seal["fit_tape_sha256"]==TAPE and seal["development_ownership_sha256"]==OWNERS
             and init["student_initialization_sha256"]==seal["initialization_sha256"]
             and seal["initialization_sha256"] not in unique and seal["teacher_sha256"]==TEACHER,
             "Paired cold state changed or a seed/state was reused.")
        unique.add(seal["initialization_sha256"])
        arms={}
        for arm in order:
            a=p/arm
            complete=bound(a/"complete.json",seal["arm_complete_sha256"][arm])
            label=f"seed-{seed}/{arm}"
            need((complete["arm"],complete["label"],complete["seed"],complete["scientific_updates"],
                  complete["owned_training_targets"],complete["owned_development_targets"])==(arm,label,seed,32,TOKENS,DEV)
                 and (complete["coefficient"],complete["relation_occurrences"])==
                       ((.025,EDGES) if arm==L2 else (0,0))
                 and complete["fit_tape_sha256"]==TAPE and complete["ownership_sha256"]==OWNERS
                 and complete["initialization_sha256"]==seal["initialization_sha256"]
                 and complete["teacher_sha256"]==TEACHER,"Completed arm differs from the registered pair or endpoint.")
            trace=a/"fit-attempts.jsonl"
            need(sha(trace)==complete["fit_attempts_sha256"]
                 and bound(a/"restore.json",complete["initial_state_sha256"])==init,
                 "Arm fit trace or paired initial state changed.")
            fit=collect_attempts(journal(trace),[m for m in fits if m["arm"]==label],witness,arm)
            need(fit==(complete["physical_attempts"],complete["physical_training_target_presentations"],complete["verified_amp_skips"]),
                 "Original precharges and sealed fit attempt counts differ.")
            checkpoint=a/"student.latest.pt"
            need(checkpoint.stat().st_size==complete["checkpoint_bytes"] and
                 (not verify_checkpoints or sha(checkpoint)==complete["checkpoint_sha256"]),
                 "Retained peer checkpoint does not match its original terminal receipt.")
            endpoint=bound(a/"endpoint-0032.json",complete["endpoint_sha256"])
            need((endpoint["arm"],endpoint["step"],endpoint["owned_targets"])==(label,DOSE,DEV),
                 "Wrong sole terminal step or score denominator.")
            own=[m for m in evaluations if m["arm"]==label]
            reduced=[]
            for n,(h,article,charged,original) in enumerate(zip(
                complete["article_sha256"],expected,own,endpoint["articles"],strict=True)):
                r=bound(a/"dev-step-0032"/f"article-{n:02d}.json",h)
                need(r==original,"An endpoint by-article sum differs from its original sidecar.")
                reduced.append({**reduce_article(r,article,charged),"native_sha256":h})
            need(len(reduced)==28,"Omitted fixed native article.")
            arms[arm]={"endpoint_sha256":complete["endpoint_sha256"],"checkpoint_sha256":complete["checkpoint_sha256"],
                       "complete_sha256":seal["arm_complete_sha256"][arm],"articles":reduced,
                       "physical_fit_targets":fit[1],"physical_attempts":fit[0],"verified_amp_skips":fit[2],
                       "setup_wall_s":complete["setup_wall_s"],"fit_wall_s":complete["fit_wall_s"],
                       "score_wall_s":complete["evaluation_wall_s"],"arm_wall_s":complete["arm_wall_s"],
                       "synchronized_update_wall_s":complete["summed_synchronized_update_wall_s"],
                       "peak_eval_allocated_bytes":complete["max_evaluation_allocated_bytes"],
                       "peak_eval_reserved_bytes":complete["max_evaluation_reserved_bytes"],
                       "peak_update_allocated_bytes":complete["max_update_allocated_bytes"],
                       "peak_update_reserved_bytes":complete["max_update_reserved_bytes"]}
        collected.append({"index":row["index"],"seed":seed,"arm_order":order,"arms":arms,
                          "initialization_sha256":seal["initialization_sha256"],"pair_seal_sha256":entry["seal_sha256"]})
    return {"execution_id":ID,"schema":ID+"-compact-v1","status":"complete","gate_sha256":gate_sha,
            "observer_sha256":outer_sha,"checkpoint_bytes_reverified":verify_checkpoints,
            "native_status_sha256":sha(root/"public-status.json"),"native_pid":native["pid"],
            "outer_wall_s":duration,"native_wall_s":native["native_whole_s"],"source_sha256":gate["source_sha256"],
            "prior_wave_outer_s":gate["prior_wave_outer_gpu_s"],"fit_tape_sha256":TAPE,
            "early_roster_sha256":ROSTER,"development_ownership_sha256":OWNERS,"pairs":collected}


def estimate(receipt):
    need(receipt["status"]=="complete" and receipt["execution_id"]==ID
         and receipt["early_roster_sha256"]==ROSTER and receipt["development_ownership_sha256"]==OWNERS
         and tuple(row["seed"] for row in receipt["pairs"])==FRESH_SEEDS,
         "Only the complete frozen six-seed cohort supports the registered interval.")
    common=None
    cases=[]
    for row in receipt["pairs"]:
        pair={}
        for arm in (KD,L2):
            values=row["arms"][arm]["articles"]
            key=[(v["article_id"],v["owned_targets"],v["owner_keys_sha256"]) for v in values]
            if common is None:
                common=key
            need(common==key and len({v[0] for v in key})==28 and sum(v[1] for v in key)==DEV,
                 "Unmatched or duplicate article owners.")
            pair[arm]={v["article_id"]:(Fraction.from_float(float.fromhex(v["flat_nll_hex"])),v["owned_targets"])
                       for v in values}
        cases.append((row["seed"],pair))
    ids=[v[0] for v in common]
    def panel(subset):
        seeds=[]
        for seed,pair in cases:
            k,r=(sum(pair[arm][name][0] for name in subset) for arm in (KD,L2))
            n=sum(pair[KD][name][1] for name in subset)
            seeds.append({"seed":seed,"owned_targets_per_arm":n,"ordinary_nll":float(k/n),"row_l2_nll":float(r/n),
                        "delta":float((r-k)/n),"ordinary_ppl":math.exp(float(k/n)),"row_l2_ppl":math.exp(float(r/n))})
        x=[v["delta"] for v in seeds]
        mean=fmean(x)
        sd=stdev(x)
        se=sd/math.sqrt(6)
        h=CRITICAL_DF5*se
        lo,hi=mean-h,mean+h
        return {"per_seed":seeds,"mean":mean,"sd":sd,"se":se,"df":5,"ci95":[lo,hi],"favorable_pairs":sum(v<0 for v in x),
                "paper_benefit_excluded":lo>-PRIMARY,"revised_context_excluded":lo>-CONTEXT,"practical_benefit_excluded":lo>-.02,
                "registered_favorable":mean<=-PRIMARY and hi<0}
    omit26=[a for a in ids if a not in DROP]
    need(len(omit26)==26 and sum(n for key,n,_ in common if key not in DROP)==115741,
         "The predetermined article sensitivity subset differs.")
    return {"primary28":panel(ids),"fixed26":panel(omit26),
            "omit_one_mean28":{a:panel([b for b in ids if b!=a])["mean"] for a in ids},
            "omit_one_mean26":{a:panel([b for b in omit26 if b!=a])["mean"] for a in omit26}}


def write(path,value):
    with path.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    c=sub.add_parser("collect")
    c.add_argument("--root",type=Path,required=True)
    c.add_argument("--observer",type=Path,required=True)
    c.add_argument("--observer-sha256",required=True)
    c.add_argument("--output",type=Path,required=True)
    c.add_argument("--roster",type=Path,required=True)
    c.add_argument("--verify-checkpoints",action="store_true")
    a=sub.add_parser("analyze")
    a.add_argument("--compact",type=Path,required=True)
    a.add_argument("--compact-sha256",required=True)
    a.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.mode=="collect":
        need(not args.output.resolve().is_relative_to(args.root.resolve()),"Do not write into original native escrow.")
        value=collect(args.root,args.observer,args.observer_sha256,args.roster,args.verify_checkpoints)
    else:
        value=estimate(bound(args.compact,args.compact_sha256))
    write(args.output,value)


if __name__=="__main__":
    main()
