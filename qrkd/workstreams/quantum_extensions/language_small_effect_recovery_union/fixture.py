"""Exercise the exact released masked actor and inference input shapes using only fabricated endpoints."""
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

import postmask as bridge
import prefix_witness

ACTOR="a9505f5c782094fd802088051f1799d27b733bf6"
ORIGINAL="8013d818a618a6cbe8d1c8cebc636963b6005687"
TENSOR="workstreams/tensor_networks/language_small_effect_outcomes/"
EXPERIMENT="workstreams/experiments/language_small_effect_recovery/"


def blob(ref):
    return subprocess.check_output(["git","show",ref])


def load(ref,name):
    m=ModuleType(name);m.__file__=str(Path(__file__).resolve().parent/name)
    sys.modules[name]=m
    exec(compile(blob(ref),ref,"exec"),m.__dict__)
    return m


def encoded(value):
    return (json.dumps(value,sort_keys=True,allow_nan=False)+"\n").encode()


def put(path,value):
    raw=value if isinstance(value,bytes) else encoded(value)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def prepare(root,native,scope,reduce):
    old,new=root/"first",root/"recovery"
    roster=json.loads(blob("139f918:workstreams/tensor_networks/language_small_effect_roster/roster.json"))
    known=json.loads(blob("HEAD:workstreams/quantum_extensions/language_small_effect_blinding/reference.json"))["articles"]
    tape=blob("31a0eb5:handoff/language-pair-coverage-v1/gmatch/runner/training-witness.json")
    prefix=roster["confirmation"][:11]
    assert sha256(tape).hexdigest()=="837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
    witness=json.loads(tape)["steps"]
    put(old/"fit-witness.json",tape)
    put(old/"legacy-lu1-construction-plan.json",{"development":{"ownership_sha256":native.OWNERS,"owned_targets":118080,
        "articles":[{"document_id":x["id"],"owned_targets":x["owned"]} for x in known]}})
    oldlog,newlog=[{"event":"launch","gate_sha256":scope.GATE}],[{"event":"launch"}]
    oldclock={"elapsed_process_s":native.OLD_WALL,"exit_code":1,"job_active_processes_at_exit":0}
    oldobs=put(root/"old-outer.json",oldclock)
    prior=put(root/"old-terminal.json",{**oldclock,"status":"incomplete","pairs_completed":10,"arms_completed":20,
          "native_pid":101,"finished_utc":"2000-01-01T00:00:00Z"})
    template_sha=sha256(b"synthetic supervisor").hexdigest()
    charge=[0,0];index=[];final_seal=None;original_prefix=None;control_pulls=[]
    for row in prefix:
        i,seed=row["index"],row["master_seed"]
        dest=old if i<=10 else new
        pair=dest/"escrow"/f"seed-{seed}"
        init=put(pair/"initial-state.json",{"synthetic":seed})
        seal=dict(index=i,seed=seed,arm_order=row["arm_order"],initialization_sha256=init,paired_initial_state_sha256=init,
                  fit_tape_sha256=scope.TAPE,development_ownership_sha256=native.OWNERS,teacher_sha256=native.TEACHER,
                  arm_complete_sha256={})
        oracle={}
        for arm in row["arm_order"]:
            label=f"seed-{seed}/{arm}";directory=pair/arm
            entries=[];sidecars=[];hashes=[]
            for j,st in enumerate(witness,1):
                stage=int(i==11 and (arm==scope.CAND or j>31))
                charge[stage]+=1
                (oldlog,newlog)[stage].append(dict(event="update_attempt",arm=label,global_attempt=charge[stage],logical_step=j,
                                                  expected_owned_targets=st["owned_targets"]))
                entries.append(encoded(dict(logical_step=j,arm_attempt=j,charged_attempt=charge[stage],owned_targets=st["owned_targets"],
                    batch_sha256=st["batch_sha256"],reference_relation_sha256=st["relation_sha256"],pair_occurrences=st["pair_occurrences"] if arm==scope.CAND else 0,
                    observation=dict(adam_step_before=j-1,adam_step_after=j,outcome="applied",optimizer_step_calls=1))))
            if i==11 and arm==scope.KD:
                original_prefix=put(old/"escrow"/f"seed-{seed}"/arm/"fit-attempts.jsonl",b"".join(entries[:31]))
            trace=put(directory/"fit-attempts.jsonl",b"".join(entries))
            trace_initial=put(directory/"restore.json",{"synthetic":seed})
            assert trace_initial==init
            cp=b"fabricated checkpoint "+label.encode()
            cp_sha=put(directory/"student.latest.pt",cp)
            sc=[]
            for j,x in enumerate(known):
                # Every outcome/ppl here is synthetic. Known target IDs and counts are structural regression inputs.
                val=x["owned"]*(4.+(i+j)*.001+(.002 if arm==scope.CAND else 0))
                sc.append(val)
                art=dict(article_id=x["id"],dev_ids_sha256=native.OWNERS,per_article=dict(valid_tokens=x["owned"],
                    total_nll=val,mean_nll=val/x["owned"],perplexity=math.exp(val/x["owned"]),owned_key_sha256=x["keys"],
                    nll_precision="float64",attention_execution="independent right-padded public causal rows",
                    documents=[dict(id=x["id"],owned_targets=x["owned"],nll_sum=val)]))
                sidecars.append(art);hashes.append(put(directory/"dev-step-0127"/f"article-{j:02d}.json",art))
                (oldlog,newlog)[int(i==11)].append(dict(event="evaluation_attempt",arm=label,doc_id=x["id"],owned_targets=x["owned"],logical_step=127))
            ep=put(directory/"endpoint-0127.json",dict(arm=label,step=127,owned_targets=118080,articles=sidecars,
                       nll_sum=math.fsum(sc),mean_nll=math.fsum(sc)/118080,perplexity=math.exp(math.fsum(sc)/118080)))
            meta=dict(arm=arm,label=label,seed=seed,scientific_updates=127,physical_attempts=127,verified_amp_skips=0,
                owned_training_targets=32976,physical_training_target_presentations=32976,owned_development_targets=118080,
                initialization_sha256=init,teacher_sha256=native.TEACHER,fit_tape_sha256=scope.TAPE,ownership_sha256=native.OWNERS,
                coefficient=.025 if arm==scope.CAND else 0,relation_occurrences=507 if arm==scope.CAND else 0,fit_attempts_sha256=trace,
                initial_state_sha256=init,checkpoint_sha256=cp_sha,checkpoint_bytes=len(cp),endpoint_sha256=ep,article_sha256=hashes)
            seal["arm_complete_sha256"][arm]=put(directory/"complete.json",meta)
            oracle[arm]=sc
        hd=put(pair/"seal.json",seal)
        control_pulls.append(oracle)
        if i<=10:index.append(dict(seed=seed,index=i,seal_sha256=hd,physical_attempts=254))
        else:final_seal=hd
    assert charge==[2571,223]
    ix=put(old/"escrow"/"closing-index.json",index)
    oldstat=put(old/"public-status.json",dict(status="paused_partial",arms_closed=20,pairs_closed=10,cohort_commitment_sha256=ix))
    gate={"original_closing_index_sha256":ix,"original_public_status_sha256":oldstat,"supervisor_sha256":template_sha,
          "recovery_source_sha256":{"fixture":sha256(b"fixture").hexdigest()}}
    gs=put(new/"recovery-grant.json",gate)
    newobs=put(root/"new-outer.json",dict(packet="W2-SMALL-R1-C-R2",synthetic=False,native_pid=202,exit_code=0,active_at_exit=0,
               hard_timeout=False,monitor_error=False,matched_argv=True,started_utc="2000-01-02T00:01:00Z",
               elapsed_process_s=99.125,supervisor_sha256=template_sha))
    put(new/"identity.json",dict(pid=202,source_sha256=gate["recovery_source_sha256"],gate_sha256=gs))
    ns=put(new/"public-status.json",dict(status="complete",seed=bridge.LAST,pid=202,arms_completed=2,seal_sha256=final_seal,
        recovery_gate_sha256=gs,original_gate_sha256=scope.GATE,decision_lock_sha256=scope.LOCK,original_terminal_sha256=prior,
        new_physical_attempts=223,new_fit_targets=57843,new_scored_targets=236160,inner_wall_s=73.,no_outcomes_released=True))
    ledgers=[]
    for records,path,gate_digest,status in ((oldlog,old,scope.GATE,"paused_partial"),(newlog,new,gs,"complete")):
        records.append({"event":"exit","status":status})
        ledgers.append(put(path/"budget.jsonl",b"".join(encoded({**v,"gate_sha256":gate_digest}) for v in records)))
    return dict(original=old,recovery=new,roster=roster,articles=known,gate=gate,gate_sha=gs,old_outer=root/"old-outer.json",
                new_outer=root/"new-outer.json",new_outer_sha=newobs,original_terminal=root/"old-terminal.json",new_status_sha=ns),\
           [(native,"FIRST_TERMINAL",prior),(native,"OLD_OUTER",oldobs),(native,"OLD_BUDGET",ledgers[0]),
            (bridge,"OLD_OUTER",oldobs),(bridge,"OLD_INDEX",ix),(bridge,"PREFIX_SHA",original_prefix)],control_pulls


def run():
    scope=load(ACTOR+":"+EXPERIMENT+"scope.py","scope")
    load(ACTOR+":"+EXPERIMENT+"recover.py","recover")
    load(ACTOR+":"+EXPERIMENT+"dispatch.py","dispatch")
    actor=load(ACTOR+":"+EXPERIMENT+"union.py","union")
    reducer=load(ORIGINAL+":"+TENSOR+"reduce.py","reduce")
    compact=load(ORIGINAL+":"+TENSOR+"compact.py","compact")
    with TemporaryDirectory() as directory, ExitStack() as substitutions:
        root=Path(directory)
        values,substitute,oracle=prepare(root,actor,scope,reducer)
        for obj,k,v in substitute:substitutions.enter_context(patch.object(obj,k,v))
        calls=[]
        native_compact=compact.compact_arm
        def measured_arm(*args):
            calls.append(args[1])
            return native_compact(*args)
        substitutions.enter_context(patch.object(compact,"compact_arm",measured_arm))
        def collect():return bridge.compact_after_closure(actor,compact,reducer,**values)
        # Corrupt the final sidecar. No article reader callback may run even on the first intact pair.
        damaged=values["recovery"]/"escrow"/f"seed-{bridge.LAST}"/scope.CAND/"dev-step-0127"/"article-27.json"
        clean=damaged.read_bytes();damaged.write_bytes(clean+b" ")
        try:
            collect()
        except ValueError:
            assert not calls
        else:
            raise AssertionError("A late bad hash opened scores")
        damaged.write_bytes(clean)
        with patch.object(prefix_witness,"PREFIX_SHA",bridge.PREFIX_SHA):
            trace=Path("escrow")/f"seed-{bridge.LAST}"/scope.KD/"fit-attempts.jsonl"
            mirror=root/"mirror"
            put(mirror/trace,(values["original"]/trace).read_bytes())
            pr=prefix_witness.witness(values["original"],values["recovery"],mirror)
            assert pr["independently_mounted_mirror_sha256"] == bridge.PREFIX_SHA
            put(mirror/trace,(mirror/trace).read_bytes()+b" ")
            try:
                prefix_witness.witness(values["original"],values["recovery"],mirror)
            except ValueError:
                pass
            else:
                raise AssertionError("Altered independent mirror passed masked custody")
            assert pr["actual_preserved_source_sha256"] == pr["actual_recovered_first_31_sha256"] == bridge.PREFIX_SHA
            assert pr["original_bytes"] == pr["recovered_first_31_bytes"] and pr["scientific_endpoint_files_opened"] == 0
        output=collect()
        assert len(calls)==22 and all(pair["arms"][arm]["article_nll_sums"]==oracle[i][arm]
                for i,pair in enumerate(output["pairs"]) for arm in pair["arm_order"])
        refdir=root/"registered_inference"
        for filename in ("decision.py","inference.py"):
            put(refdir/filename,blob("090e766:workstreams/reviewer/language_small_effect/"+filename))
        score=reducer.reduce_stage(output,values["articles"],reducer.reviewer_inference(refdir))
        assert score["master_seed_order"]==[s["master_seed"] for s in values["roster"]["confirmation"][:11]]
        assert all(math.isclose(z,.002,abs_tol=5e-15) for z in score["primary_28"]["seed_differences_nats"])
        ledger=reducer.resource_ledger([output])["by_stage"]["confirmation"]
        assert ledger["outer_wall_s"]==math.fsum([1623.170999999973,99.125])
        assert sum(len(c["article_sha256"]) for c in output["native_members"])==616
        # Mutate the original prefix after successful compaction. It must fail before entering scientific reducer.
        calls.clear()
        trace_rel=Path("escrow")/f"seed-{bridge.LAST}"/scope.KD/"fit-attempts.jsonl"
        partial=values["original"]/trace_rel
        complete=values["recovery"]/trace_rel
        retained=complete.read_bytes()
        complete.write_bytes(partial.read_bytes()+retained)
        try:bridge.check_prefix(values["original"],values["recovery"],bridge.PREFIX_SHA)
        except ValueError:pass
        else:raise AssertionError("158 rows double-counting all 31 original updates passed")
        complete.write_bytes(retained)
        wrong={**values,"new_outer":values["old_outer"],"new_outer_sha":bridge.OLD_OUTER}
        try:bridge.compact_after_closure(actor,compact,reducer,**wrong)
        except (ValueError,KeyError):assert not calls
        else:raise AssertionError("One old physical observer was double-charged")
        leaked=dict(values["roster"])
        leaked["confirmation"]=[leaked["pilot"][0],*leaked["confirmation"][1:]]
        try:bridge.compact_after_closure(actor,compact,reducer,**{**values,"roster":leaked})
        except ValueError:assert not calls
        else:raise AssertionError("Pilot entered eleven locked confirmation seeds")
        partial.write_bytes(partial.read_bytes()+b"\n")
        try:collect()
        except ValueError:assert not calls
        else:raise AssertionError("Changed preserved prefix passed")
    return {"synthetic":True,"actual_confirmation_value_reads":0,"actor_commit":ACTOR,"original_reducer_commit":ORIGINAL,
            "old_scientific_updates":2571,"old_physical_owners":667629,"old_partial_updates":31,"old_partial_owners":8109,
            "new_scientific_updates":223,"new_physical_owners":57843,"new_kd_steps":96,"new_r1_steps":127,
            "prefix_receipt_with_matching_independent_mirror":True,"mutated_mirror_rejected":True,
            "repeated_31_row_append_rejected":True,"old_observer_charged_twice_rejected":True,
            "synthetic_pilot_injection_rejected":True,"returned_articles":616,"all_pairs_exactly_match_fabricated_original_inputs":True,
            "forged_last_sidecar_or_mutated_prefix_blocks_before_scientific_read":True,"synthetic_measured_ledger":ledger}


if __name__=="__main__":print(json.dumps(run(),indent=2))
