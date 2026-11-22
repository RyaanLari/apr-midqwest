"""Check a complete native EARLY32 archive in two passes. No checkpoint model is constructed."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

from analysis import canonical,checked,reference
from endpoints import after_closure,decode,require,sha
from roster_review import ARMS,audit,git
from source_review import review

ID="W2-EARLY32"
PANEL="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
TAPE="49de950a17afd4aa249902b4f2f1d97ac49faf5acd91a71837dca148debb710f"
TEACHER="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
SCRATCH="67c1c6294d9a8a083f4df217519b4616b7feed3c:workstreams/tensor_networks/language_early32_roster/paired-state.json"
HERE=Path(__file__).resolve().parent


def blob(ref):
    path=Path(ref)
    return path.read_bytes() if path.is_file() else git("show",ref)


class Native:
    def __init__(self,reference,expected):
        raw=blob(reference)
        require(sha(raw)==expected,"Archive SHA")
        self.z=ZipFile(BytesIO(raw))
        names=self.z.namelist()
        require(len(names)==len(set(names)),"Duplicated archive entry")
        status,=[s for s in names if s=="public-status.json" or s.endswith("/public-status.json")]
        self.prefix=status[:-len("public-status.json")]

    def read(self,rel):
        return self.z.read(self.prefix+rel)

    def json(self,rel):
        return decode(self.read(rel))

    def lines(self,rel):
        return [decode(r) for r in self.read(rel).splitlines()]


def custody(n,grant,external):
    sign=review()
    rows=audit()["rows"]
    prefix,articles=reference()
    tiny=checked(SCRATCH,sign["tiny_state_witness_sha256"])
    term=n.json("public-status.json")
    gate_bytes=n.read("gate.json")
    grant_sha=sha(gate_bytes)
    require(gate_bytes==blob(grant) and term["gate_sha256"]==grant_sha and
            term["execution_id"]==ID and term["status"]=="complete" and term["phase"]=="terminal"
            and term["outcome_released"] is False,"Incomplete or unrelated native terminal")
    gd=decode(gate_bytes)
    runtime=n.json("identity.json")
    require(gd["status"]=="authorized" and gd["early_registration_sha256"]==sign["early_registration_sha256"] and
            gd["early_roster_sha256"]==sign["early_roster_sha256"] and gd["fit_prefix_sha256"]==TAPE and
            gd["independent_source_review_sha256"]==sha((HERE/"SOURCE-REVIEW.json").read_bytes()) and
            gd["limits"]==sign["limits"] and gd["source_sha256"]==runtime["source_sha256"]==term["source_sha256"]==sign["source_sha256"],
            "Source and gate")
    require((term["locked_n"],term["pairs_closed"],term["arms_closed"],term["scientific_applied_updates_in_sealed_arms"],
             term["scientific_fit_targets_in_sealed_arms"],term["score_targets"])==(6,6,12,384,100380,1416960) and
            runtime["development_ownership_sha256"]==PANEL and runtime["teacher_sha256"]==TEACHER and
            runtime["fit_tape_sha256"]==TAPE and n.json("fit-witness-prefix.json")==prefix and
            canonical(n.json("fitting-prefix-ordered.json"))==TAPE and n.json("locked-roster.json")==rows,"Terminal population")
    real=blob(external)
    observer=decode(real)
    require(observer["gate_sha256"]==grant_sha and observer["synthetic"] is False and observer["native_pid"]==term["pid"]
            and observer["native_pid"]!=observer["launcher_pid"] and observer["exit_code"]==0 and
            observer["hard_timeout"] is False and not observer["monitor_error"] and observer["matched_argv"] and
            observer["active_at_exit"]==0 and observer["wall_cap_s"]==600 and 0<term["native_whole_s"]<=observer["elapsed_process_s"]<=600,
            "External process closure")
    charges=n.lines("budget.jsonl")
    require(charges[0]["event"]=="launch" and charges[0]["pid"]==term["pid"] and charges[-1]["event"]=="exit"
            and {r["gate_sha256"] for r in charges}=={grant_sha} and len({r["segment"] for r in charges})==1,
            "One charged native job")
    updates=[r for r in charges if r["event"]=="update_attempt"]
    evaluations=[r for r in charges if r["event"]=="evaluation_attempt"]
    require(len(charges)==len(updates)+len(evaluations)+2 and len(updates)==term["physical_attempts"]<=420
            and [r["global_attempt"] for r in updates]==list(range(1,len(updates)+1)) and len(evaluations)==336,
            "Physical attempt census")
    raw_index=n.read("escrow/closing-index.json")
    index=decode(raw_index)
    require(sha(raw_index)==term["cohort_commitment_sha256"] and len(index)==6,"Six-pair cohort commitment")
    cells=[];arm_cost=[];initials=[];ordinary_targets=0;total_skips=0
    for roster,ix,scratch in zip(rows,index,tiny["rows"],strict=True):
        sid=roster["master_seed"]
        p=f"escrow/seed-{sid}/"
        require(ix["seed"]==sid and ix["index"]==roster["index"] and sha(n.read(p+"seal.json"))==ix["seal_sha256"],"Pair order/closure")
        sealed=n.json(p+"seal.json")
        init=n.json(p+"initial-state.json")
        init_h=sha(n.read(p+"initial-state.json"))
        require(sealed["seed"]==sid and sealed["arm_order"]==roster["arm_order"] and sealed["paired_initial_state_sha256"]==init_h
                and sealed["teacher_sha256"]==init["teacher_sha256"]==TEACHER and sealed["initialization_sha256"]==init["student_initialization_sha256"]
                and init["rng"]["cpu"]==scratch["paired_cpu_dropout_rng_sha256"] and init["seed"]==sid and
                (init["initialization_seed"],init["dropout_seed"])==(roster["initialization_seed"],roster["dropout_seed"])
                and init["optimizer_empty"] and init["cold_start"] and init["checkpoint_donor"] is None
                and init["ownership_sha256"]==PANEL and init["fit_tape_sha256"]==TAPE,"Real paired cold identity")
        initials.append(init["student_initialization_sha256"])
        pair_attempts=0;pair_phy=0;pair_skips=0
        for arm in roster["arm_order"]:
            home=p+arm+"/"
            label=f"seed-{sid}/{arm}"
            report=n.json(home+"complete.json")
            trace=n.lines(home+"fit-attempts.jsonl")
            require(sha(n.read(home+"complete.json"))==sealed["arm_complete_sha256"][arm] and
                    sha(n.read(home+"fit-attempts.jsonl"))==report["fit_attempts_sha256"] and
                    init_h==sha(n.read(home+"restore.json"))==report["initial_state_sha256"] and
                    report["initialization_sha256"]==init["student_initialization_sha256"] and
                    report["teacher_sha256"]==TEACHER and report["ownership_sha256"]==PANEL and
                    report["fit_tape_sha256"]==TAPE and (report["label"],report["seed"],report["arm"],report["coefficient"],
                    report["scientific_updates"],report["owned_training_targets"],report["relation_occurrences"])==
                    (label,sid,arm,0 if arm==ARMS[0] else .025,32,8365,0 if arm==ARMS[0] else 128),
                    "Native arm identity/dose")
            a=0;ns=0;fit=0;physical=0
            bound=[u for u in updates if u["arm"]==label]
            for i,(r,u) in enumerate(zip(trace,bound,strict=True),1):
                w=prefix[a]
                require(r["logical_step"]==u["logical_step"]==a+1==w["step"] and
                        r["charged_attempt"]==u["global_attempt"] and r["arm_attempt"]==i and
                        r["owned_targets"]==u["expected_owned_targets"]==w["owned_targets"] and
                        (r["batch_sha256"],r["reference_relation_sha256"])==(w["batch_sha256"],w["relation_sha256"])
                        and r["pair_occurrences"]==(0 if arm==ARMS[0] else 4),"Physical/logical fitting journal")
                ob=r["observation"]; value=r["values"]
                physical+=w["owned_targets"]
                require(value["valid_targets"]==w["owned_targets"] and ob["adam_step_before"]==a,"Native CE/KD dose")
                if arm==ARMS[0]:
                    require(value["relation"] is None,"Unexpected ordinary relation")
                else:
                    rel=value["relation"]
                    require(canonical({k:rel[k] for k in ("keys","pairs","triples")})==w["relation_sha256"]
                            and rel["pairs"]==[[0,1],[1,2],[0,1],[2,3]],"Native ordered relation")
                loss=(.5*value["task_ce_sum"]+.5*value["kd_sum"])/w["owned_targets"]
                if arm==ARMS[1]:
                    loss+=.025*value["relation"]["raw_losses"]["relation"]
                require(math.isclose(value["objective"],loss,rel_tol=0,abs_tol=3e-6),"Weighted native objective")
                if ob["outcome"]=="applied":
                    require(ob["optimizer_step_calls"]==1 and ob["adam_step_after"]==a+1 and
                            all(v==0 for _,v in ob["amp_found_inf"]),"Actual Adam update")
                    a+=1;fit+=w["owned_targets"]
                else:
                    require(ob["outcome"]=="amp_skip" and ob["optimizer_step_calls"]==0 and ob["adam_step_after"]==a
                            and any(v>0 for _,v in ob["amp_found_inf"]) and bool(ob["retry_rng_hashes"]),"Retry held fixed")
                    ns+=1
            require((a,fit,ns,len(trace),physical)==(32,8365,report["verified_amp_skips"],report["physical_attempts"],
                    report["physical_training_target_presentations"]) and len(trace)<=35 and ns<=3,"Applied arm totals")
            pair_attempts+=len(trace);pair_phy+=physical;pair_skips+=ns
            require([(r["logical_step"],r["doc_id"],r["owned_targets"]) for r in evaluations if r["arm"]==label]==
                    [(32,v["id"],v["owned"]) for v in articles] and report["owned_development_targets"]==118080,
                    "Exactly one complete development panel at update 32")
            require(len(report["article_sha256"])==28,"All member hashes")
            cells.append(dict(seed=sid,arm=arm,endpoint_path=home+"endpoint-0032.json",endpoint_sha256=report["endpoint_sha256"],
                              articles=[dict(id=v["id"],path=home+f"dev-step-0032/article-{j:02}.json",sha256=h)
                                        for j,(v,h) in enumerate(zip(articles,report["article_sha256"],strict=True))]))
            timing_keys=("setup_wall_s","fit_wall_s","summed_synchronized_update_wall_s","evaluation_wall_s","arm_wall_s",
                         "max_update_allocated_bytes","max_update_reserved_bytes","max_evaluation_allocated_bytes","max_evaluation_reserved_bytes")
            arm_cost.append(dict(seed=sid,arm=arm,physical_attempts=len(trace),physical_fit_targets=physical,
                                 checkpoint_sha256=report["checkpoint_sha256"],checkpoint_bytes=report["checkpoint_bytes"],
                                 **{k:report[k] for k in timing_keys}))
        require((pair_attempts,pair_phy,pair_skips)==(ix["physical_attempts"],ix["physical_training_target_presentations"],
                                                      ix["verified_amp_skips"]),"Pair physical charge")
        ordinary_targets+=pair_phy;total_skips+=pair_skips
    require(len(set(initials))==6 and [r["arm"] for r in evaluations][::28]==
            [f"seed-{c['seed']}/{c['arm']}" for c in cells] and ordinary_targets==term["physical_fit_targets_in_sealed_pairs"]
            and total_skips==term["verified_amp_skips_in_sealed_pairs"],"Whole-study physical membership")
    ordered_charges=[(r["event"],r.get("arm")) for r in charges[1:-1]]
    expected_charges=[]
    for arm in arm_cost:
        label=f"seed-{arm['seed']}/{arm['arm']}"
        expected_charges.extend([("update_attempt",label)]*arm["physical_attempts"])
        expected_charges.extend([("evaluation_attempt",label)]*28)
    require(ordered_charges==expected_charges,"Native arm order or scoring before prescribed optimizer dose")
    cost=dict(archive_eligible=True,native_pid=term["pid"],gate_sha256=grant_sha,physical_seconds=observer["elapsed_process_s"],
              native_seconds=term["native_whole_s"],observer_sha256=sha(real),physical_attempts=len(updates),
              scientific_applications=384,scientific_fit_targets=100380,physical_fit_targets=ordinary_targets,
              skips=total_skips,development_presentations=1416960,article_files=336,closed_arms=12,
              unique_full_model_initializations=len(set(initials)),arm_cost=arm_cost)
    return rows,cells,cost


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source");p.add_argument("source_sha");p.add_argument("grant");p.add_argument("observer")
    p.add_argument("--scores-after-closure",action="store_true")
    args=p.parse_args()
    n=Native(args.source,args.source_sha)
    roster,cells,cost=custody(n,args.grant,args.observer)
    result=dict(operational=cost)
    if args.scores_after_closure:
        result["science"]=after_closure(roster,cells,n.read)
    print(json.dumps(result,indent=2,allow_nan=False))
