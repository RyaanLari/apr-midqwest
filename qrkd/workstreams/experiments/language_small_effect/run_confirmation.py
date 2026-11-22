"""Conditionally confirm the fixed small-effect pairing on the sealed fresh roster prefix."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from contract import BASE, DEVICE, DEV, DOSE, EDGES, INPUT, KD, L2, MAX_ARM_ATTEMPTS, NODE, OWNER, OWNERS, PRIOR, TAPE, TOKENS
from contract import load, need, read, sha
import run_pilot as pilot
from fit import train_and_score

HERE = Path(__file__).resolve().parent
ID = "W2-SMALL-R1-C"
UPSTREAM = {"contract.py":"96f5ad40cd1740deb31ea66de951022c4ced24ebad568291f8665c756b29382a",
            "fit.py":"06f811212609285493eca4a1b5c54edd24662ba4b4debfb96d2a350f565d384f",
            "run_pilot.py":"782ef55b079e773400dc44ddbe5d6ccb30907a54d7b323ce5936f7486cf018bc"}
PRIMARY = 0.0013292435495019404
N_MIN, N_MAX = 8, 72
WAVE = 14400
OUTER_MAX = 10800
PILOT_MAX = 1200
SCALE_90 = 1.5718733025076328
ELIGIBLE = "variance_and_wall_eligible_pending_signed_confirmation_release"
BLIND_FIELDS = {
    "schema","scope","status","source_sha256","roster_sha256","threshold_sha256","escrow_sha256",
    "complete_pairs","complete_arms","owners_per_arm","applied_per_arm","scope_verified","sample_sd_nats",
    "sigma_upper90_nats","empirical_zero_sd","n_required_within_cap","confirmation_n","all_pilot_gpu_wall_s",
    "remaining_uncommitted_wave_s","reserved_s_per_confirmatory_pair","required_confirmation_wall_s",
    "available_confirmation_wall_s",
}
THRESHOLD_TABLE = "e3b340a4942d4adb1a1265b914a5f4bff23a494e4b0a58ed3647c173f92e2c5b"
MASKED_RECEIVER = "394f7f281f9ac2d6596face2b1fbf30c56d9627a4fe916e7aaea8ec11492c728"


def public_number(value):
    return type(value) in (int,float) and math.isfinite(value) and value >= 0


def checked_roster(raw):
    pilot_rows = pilot.roster_pilot(raw)
    ordered = raw["confirmation"]
    fields = ("master_seed","initialization_seed","dropout_seed")
    need(len(ordered) == N_MAX and [r["index"] for r in ordered] == list(range(1,N_MAX+1))
         and all(r["stage"]=="confirmation" and len(r["arm_order"])==2 and set(r["arm_order"])=={KD,L2}
                 and all(type(r[k]) is int and r[k]>=0 for k in fields) for r in ordered)
         and all(len({r[k] for r in ordered+pilot_rows}) == N_MAX+len(pilot_rows) for k in fields)
         and not ({209837,209849} & {r["master_seed"] for r in ordered})
         and all(ordered[i]["arm_order"] == ordered[i+1]["arm_order"][::-1] for i in range(0,N_MAX,2)),
         "Confirmation seed roster is not the frozen disjoint, source-ordered stream.")
    return ordered


def validate_lock(lock, ordered, blind_sha, review_sha):
    need(lock["execution_id"] == ID and lock["status"] == "locked_feasible" and lock["pilot_n"] == N_MIN
         and lock["roster_sha256"] == pilot.ROSTER and lock["primary_magnitude"] == PRIMARY
         and lock["masked_receiver_source_sha256"] == MASKED_RECEIVER
         and lock["no_pilot_scores_accessed"] is True and lock["fixed_before_outcome_unblinding"] is True
         and lock["pilot_blind_receipt_sha256"] == blind_sha and lock["independent_sd_cost_review_sha256"] == review_sha,
         "The prespecified blinded allocation was not locked before reading outcomes.")
    minima = (lock["required_power_n"],lock["required_precision_n"])
    final = lock["n"]
    need(all(type(n) is int and 2 <= n <= N_MAX for n in minima)
         and type(final) is int and N_MIN <= final <= N_MAX
         and final == max(N_MIN,*minima), "Locked N must meet both original design requirements.")
    rows = ordered[:lock["n"]]
    need(lock["ordered_confirmation_seed_ids"] == [r["master_seed"] for r in rows],
         "Only the first consecutive N unopened confirmation seeds are eligible.")
    wall = lock["pilot_outer_gpu_s"]
    used = lock["wave_used_gpu_s"]
    other = lock["other_live_reservations_s"]
    reserve = lock["reserved_outer_gpu_s"]
    need(all(public_number(x) for x in (wall,used,other,reserve,lock["pilot_sd_upper90"]))
         and 0 < wall <= PILOT_MAX and used >= pilot.PRIOR_WALL+wall-1e-6,
         "Pilot or wave debit omits charged physical process time.")
    need(math.isclose(reserve,len(rows)*max(150,wall/N_MIN),rel_tol=0,abs_tol=1e-8)
         and 0 < reserve <= min(OUTER_MAX,WAVE-used-other),
         "The full fixed N does not fit inside uncommitted outer device wall.")
    limits={"max_utility_wall_s":reserve,"max_utility_updates":len(rows)*2*MAX_ARM_ATTEMPTS,
            "max_evaluation_targets":len(rows)*2*DEV,"reserve_drain_s":30}
    return rows,limits


def validate_upstream(lock, blind, independent):
    n = lock["n"]
    need(set(blind) == BLIND_FIELDS and blind["schema"] == pilot.EXECUTION+"-masked-variance-v1"
         and blind["scope"] == "variance-only fixed 28-article panel"
         and blind["roster_sha256"] == pilot.ROSTER and blind["threshold_sha256"] == THRESHOLD_TABLE
         and blind["source_sha256"] == MASKED_RECEIVER
         and blind["scope_verified"] is True and blind["status"] == ELIGIBLE
         and blind["complete_pairs"] == 8 and blind["complete_arms"] == 16
         and blind["owners_per_arm"] == DEV and blind["applied_per_arm"] == DOSE,
         "The public variance-only receipt is invalid, incomplete or ineligible.")
    escrow_sha=blind["escrow_sha256"]
    need(isinstance(escrow_sha,str) and len(escrow_sha)==64 and all(c in "0123456789abcdef" for c in escrow_sha),
         "The opaque escrow commitment is missing.")
    need(independent["execution_id"] == pilot.EXECUTION and independent["stage"] == "masked_variance_decision"
         and independent["reviewer_id"] == pilot.TRUSTED_REVIEWER
         and independent["pilot_blind_receipt_sha256"] == lock["pilot_blind_receipt_sha256"]
         and independent["status"] == ELIGIBLE
         and independent["power_required_n_2_to_72"] == lock["required_power_n"]
         and independent["precision_required_n_2_to_72"] == lock["required_precision_n"],
         "The independent signed component minima or decision differ from the lock.")
    need(all(row["n_required_within_cap"] == row["confirmation_n"] == n for row in (blind,independent)),
         "Either released sizing receipt rejects the locked confirmation count.")
    s = blind["sample_sd_nats"]
    upper = lock["pilot_sd_upper90"]
    need(public_number(s) and blind["empirical_zero_sd"] is (s==0)
         and independent["pilot_sample_sd_nats"] == s
         and blind["sigma_upper90_nats"] == independent["upper_sd90"] == upper == s*SCALE_90,
         "Blinded SD or its upper bound changed between the independent receipts and lock.")
    remaining = WAVE-lock["wave_used_gpu_s"]-lock["other_live_reservations_s"]
    clocks={"all_pilot_gpu_wall_s":lock["pilot_outer_gpu_s"],"remaining_uncommitted_wave_s":remaining,
            "reserved_s_per_confirmatory_pair":max(150,lock["pilot_outer_gpu_s"]/8),
            "required_confirmation_wall_s":lock["reserved_outer_gpu_s"],
            "available_confirmation_wall_s":min(OUTER_MAX,remaining)}
    need(all(public_number(row[field]) and math.isclose(row[field],reference,rel_tol=0,abs_tol=1e-7)
             for row in (blind,independent) for field,reference in clocks.items()),
         "The complete pilot, per-pair reserve or available confirmation wall differs.")


def authorize(args, util, own, ordered):
    gate_sha=sha(args.gate)
    gate=read(args.gate)
    source=own["source_sha256"]
    need(gate_sha==args.gate_sha256 and gate["execution_id"]==ID and gate["schema"]==ID+"-grant-v1"
         and gate["status"]=="authorized" and gate["source_sha256"]==source
         and gate["independent_source_review_sha256"]==sha(args.independent_review)
         and gate["decision_lock_sha256"]==sha(args.decision_lock)
         and gate["masked_receiver_source_sha256"]==MASKED_RECEIVER
         and gate["native_commit"]==BASE and gate["input_release"]==INPUT and gate["prior_utility"]==PRIOR
         and gate["fit_tape_sha256"]==TAPE and gate["development_ownership_sha256"]==OWNERS
         and gate["registration_sha256"]==pilot.REGISTRATION and gate["roster_sha256"]==pilot.ROSTER
         and gate["paid_compute"] is False and gate["protected_lanes"] is False
         and gate["one_complete_cohort_before_effect_release"] is True
         and gate["max_invocations"]==gate["max_concurrent_gpu_owners"]==1,
         "A new, positively signed confirmation grant is required.")
    review=read(args.independent_review)
    need(review["execution_id"]==ID and review["decision"]=="accepted_small_effect_confirmation_source"
         and review["reviewer_id"]==pilot.TRUSTED_REVIEWER and review["source_sha256"]==source,
         "The confirmation-specific actor requires an independent review of these executable bytes.")
    owner=gate["owner"]
    need(owner["native_thread_id"]==args.owner_id==OWNER and owner["machine_node_sha256"]==util.machine_fingerprint()==NODE
         and owner["output_path_sha256"]==util.output_fingerprint(args.output) and owner["gpu"]["fingerprint_sha256"]==DEVICE
         and (owner["gpu"]["name"],owner["gpu"]["driver_version"],owner["gpu"]["memory.total"]) ==
            ("NVIDIA GeForce RTX 4070 Laptop GPU","610.60","8188")
         and gate["logical_cpu"]==args.cpu_core==4,
         "Owner, physical device, or isolated output binding differs.")
    lock=read(args.decision_lock)
    rows,limits=validate_lock(lock,ordered,sha(args.pilot_blind_receipt),sha(args.pilot_sd_cost_review))
    validate_upstream(lock,read(args.pilot_blind_receipt),read(args.pilot_sd_cost_review))
    need(gate["n"]==len(rows) and gate["limits"]==limits
         and gate["max_outer_invocation_s"]==limits["max_utility_wall_s"],
         "The requested physical reservation differs from the signed N/cost lock.")
    return gate,gate_sha,rows,limits


def setup(args, mini, util, helper, gate, place):
    prior=mini.verify_prior(args.prior_utility_dir,gate,util,helper)
    inputs=helper.verify_inputs(args)
    gpu=util.verify_physical_gpu(args,helper,gate)
    with (place/"native.stdout.log").open("x",encoding="utf8") as log, redirect_stdout(log), redirect_stderr(log):
        base,_,_,_,_,native=helper.load_native(args.base_root)
        runtime=helper.bind(args,base,gpu)
        args.device="cuda"
        plan,bundle=util.compile_plan(args,helper,base,lambda reg:base.model_inputs(
            args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),"weight",4.0)
        exact=load(args.exact_route,"confirmation_classical_row_l2")
        treatment,_,kernel=exact.bind(native,args.objective,args.route)
    need(util.digest(plan)==pilot.PLAN and base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA
         and all(runtime[k]==v for k,v in prior["prior_runtime_numeric_fields"].items())
         and all(not p.requires_grad and p.grad is None for p in bundle[2].parameters()) and not bundle[2].training,
         "Teacher, numeric precision, or construction does not match the original actor.")
    witness=pilot.assert_tape(base,plan,bundle,read(args.fit_witness))
    observer=load(args.amp_observer,"confirmation_native_amp_observer")
    hw={k:gpu["selected"][k] for k in ("name","driver_version","memory.total","compute_cap")}
    hw["fingerprint_sha256"]=util.gpu_fingerprint(gpu["selected"])
    runtime["gpu"]=hw
    return (base,native,treatment,observer,plan,bundle,witness),{"runtime":runtime,"kernel":kernel,"inputs":inputs,
                                                             "prior_utility":prior,"teacher_sha256":util.EXPECTED_TEACHER_CUDA}


def storage_floor(n):
    # Prior terminal model + Adam + AMP is ~364.2 MB. Charge room for every arm,
    # its raw article and step logs, and one in-flight temporary checkpoint.
    return 400_000_000*(2*n+2)


def run(args,util,helper,mini,own,grant,start):
    gate,gate_sha,rows,limits=grant
    root=args.output
    escrow=root/"escrow"
    escrow.mkdir()
    shutil.copyfile(args.gate,root/"gate.json")
    shutil.copyfile(args.decision_lock,root/"decision-lock.json")
    status,phase="failed","setup"
    budget=None
    closed=[]
    distinct=set()
    seal_count=0
    def event(action,**extra):
        row={"event":action,"phase":phase,"execution_id":ID,"utc":util.utc(),"pid":os.getpid(),**extra}
        util.append(root/"events.jsonl",row)
        print(json.dumps(row,allow_nan=False),flush=True)
    try:
        budget=util.Budget(root/"budget.jsonl",gate_sha,limits,limits["max_utility_wall_s"]/60,args.stop_file)
        event("native_start",locked_n=len(rows))
        free=shutil.disk_usage(root).free
        need(free>=storage_floor(len(rows)),"Free space cannot retain the full blinded fixed cohort.")
        actor,custody=setup(args,mini,util,helper,gate,escrow)
        base,native,treatment,observer,plan,bundle,witness=actor
        identity={"execution_id":ID,"gate_sha256":gate_sha,"decision_lock_sha256":gate["decision_lock_sha256"],
                  "source_sha256":own["source_sha256"],"fit_tape_sha256":TAPE,"donor":209837,
                  "development_ownership_sha256":OWNERS,"source_dependencies":pilot.DEPENDENCIES,
                  "roster_sha256":pilot.ROSTER,"locked_n":len(rows),"limits":limits,
                  "masked_receiver_source_sha256":MASKED_RECEIVER,
                  "storage_floor_bytes":storage_floor(len(rows)),"free_bytes_before":free,"per_arm_applied":DOSE,
                  "per_arm_fit":TOKENS,"per_arm_dev":DEV,"per_treatment_edge_occurrences":EDGES,**custody}
        identity_path=root/"identity.json"
        helper.write_json(identity_path,identity)
        helper.write_json(root/"locked-roster.json",rows)
        helper.write_json(root/"legacy-lu1-construction-plan.json",plan)
        shutil.copyfile(args.fit_witness,root/"fit-witness.json")
        event("device_ready",locked_n=len(rows),hardware=custody["runtime"]["gpu"])
        for row in rows:
            phase="pair"
            budget.guard()
            seed=row["master_seed"]
            pair=escrow/f"seed-{seed}"
            pair.mkdir()
            helper.write_json(pair/"started.json",row)
            event("pair_start",completed_pairs=len(closed),armed_pair_index=row["index"])
            reports={}
            for arm in row["arm_order"]:
                with (pair/f"{arm}.native.log").open("x",encoding="utf8") as log, redirect_stdout(log),redirect_stderr(log):
                    reports[arm]=train_and_score(args,util,helper,base,native if arm==KD else treatment,observer,
                                                 plan,bundle,witness,row,arm,pair,budget,sha(identity_path))
                seal_count+=1
                event("arm_sealed",arms_completed=seal_count,physical_attempts=budget.attempts,
                      development_targets=budget.eval_attempted)
            init=reports[KD]["initialization_sha256"]
            need(reports[L2]["initialization_sha256"]==init and init not in distinct
                 and base.model_digest(bundle[2])==custody["teacher_sha256"],
                 "Pair/shared teacher identity or between-pair initialization differs.")
            distinct.add(init)
            helper.write_json(pair/"seal.json",{"seed":seed,"index":row["index"],"arm_order":row["arm_order"],
                 "initialization_sha256":init,"teacher_sha256":custody["teacher_sha256"],"fit_tape_sha256":TAPE,
                 "development_ownership_sha256":OWNERS,"paired_initial_state_sha256":sha(pair/"initial-state.json"),
                 "arm_complete_sha256":{arm:sha(pair/arm/"complete.json") for arm in row["arm_order"]}})
            closed.append({"index":row["index"],"seed":seed,"seal_sha256":sha(pair/"seal.json"),
                           "physical_attempts":sum(r["physical_attempts"] for r in reports.values())})
            helper.write_json(escrow/"closing-index.json",closed)
            event("pair_sealed",completed_pairs=len(closed))
        phase="terminal"
        need(len(closed)==len(rows) and sum(r["physical_attempts"] for r in closed)==budget.attempts
             and budget.eval_attempted==limits["max_evaluation_targets"],"Terminal physical and enrolled dose ledger disagrees.")
        status="complete"
    except util.Paused:
        status="paused_partial"
        (escrow/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    except Exception:
        (escrow/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    finally:
        if budget is not None:
            budget.close(status)
        result={"execution_id":ID,"status":status,"phase":phase,"pid":os.getpid(),"locked_n":len(rows),
                "pairs_closed":len(closed),"arms_closed":seal_count,"gate_sha256":gate_sha,
                "physical_attempts":budget.attempts if budget else 0,"score_targets":budget.eval_attempted if budget else 0,
                "native_whole_s":time.monotonic()-start,"outcome_released":False,"source_sha256":own["source_sha256"],
                "cohort_commitment_sha256":sha(escrow/"closing-index.json") if closed else None,"finished_utc":util.utc()}
        helper.write_json(root/"public-status.json",result)
        event("native_exit",status=status,pairs_closed=len(closed),arms_closed=seal_count)
    return 0 if status=="complete" else 1


PATHS=(*pilot.PATHS,"decision-lock","pilot-blind-receipt","pilot-sd-cost-review")


def main():
    started=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("describe","verify","gpu"),required=True)
    for key in (*PATHS,"stop-file"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve())
    p.add_argument("--gate-sha256")
    p.add_argument("--owner-id")
    p.add_argument("--cpu-core",type=int,default=4)
    p.set_defaults(device_policy="rtx4070-laptop")
    args=p.parse_args()
    if args.mode=="describe":
        print(json.dumps({"execution_id":ID,"status":"conditional_no_authority","seed_domain":[N_MIN,N_MAX],
                          "outer_cap_s":OUTER_MAX,"fixed_fit_tape_sha256":TAPE,"development_ownership_sha256":OWNERS}))
        return 0
    omitted=("prior-utility-dir","gate","independent-review","output","decision-lock","pilot-blind-receipt","pilot-sd-cost-review")
    required=PATHS if args.mode=="gpu" else tuple(k for k in PATHS if k not in omitted)
    if any(getattr(args,k.replace("-","_")) is None for k in required):
        p.error("Missing required confirmation source, approved input or grant.")
    _,mini,util,helper,linked=pilot.sources(args)
    need(linked==UPSTREAM,"The frozen pilot used for the confirmation actor changed.")
    ordered=checked_roster(read(args.roster))
    own={"source_sha256":{**linked,"run_confirmation.py":sha(__file__)}}
    if args.mode=="verify":
        confirmed=helper.verify_inputs(args)
        need(sha(args.validation_projection)==util.FULL,"Published validation projection bytes differ.")
        print(json.dumps({"execution_id":ID,"status":"verified_bytes_no_accelerator","source_sha256":own["source_sha256"],
                          "prespecified_confirmation_seeds":len(ordered),"input_member_count":len(confirmed["input_members"])}))
        return 0
    if not args.owner_id or not args.gate_sha256:
        p.error("A signed new owner/grant is required.")
    signed=authorize(args,util,own,ordered)
    with util.lock(args.output.parent/".eff-family-remote-gpu.lock"):
        args.output.mkdir(exist_ok=True)
        with util.lock(args.output/".confirmation-writer.lock"):
            need(not any((args.output/r).exists() for r in ("gate.json","budget.jsonl","escrow","public-status.json")),
                 "This already charged cohort is protected from relaunch or silent refit.")
            return run(args,util,helper,mini,own,signed,started)


if __name__=="__main__":
    raise SystemExit(main())
