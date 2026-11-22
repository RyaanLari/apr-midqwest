"""Verify sealed W2-LU1 receipts and recompute article-level paired contrasts."""

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import statistics

HERE = Path(__file__).resolve().parent
WITNESS_SHA = "837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
PLAN_SHA = "54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5"
NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
INPUT = "cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
INPUT_FILES = {
    "spec002-gpt2-checkpoint-20261122T050508Z/acquisition.json":"8191551dfc12762b09dbb6167920b2f503e96e02c01f1df120a9182863556a76",
    "spec002-language-sources-20261122T045645Z/manifest.json":"a28404a9536be2cc4cee6e390dd6e7e0aac74d76a30fc01837f3cfdea21a50d1",
    "spec002-language-sources-20261122T045645Z/prepared/wikitext2-train.jsonl":"17ee9dd8854558018c2bac967156eac543cf645848fe4a5f45aaadcd77e2796a",
    "proto001-wikitext-articles-v2/language-manifest.json":"7a992eb0fef5b44d01c1af0f60c3ae06c560301fd243a489d37503f19a87bae9",
    "proto001-wikitext-articles-v2/wikitext2.selected.json":"ac4cfc7608d9cd98597440a09713e040361b0782a6f5c653ec1d361e8afe29bc",
    "proto001-wikitext-articles-v2/wikitext2.train.jsonl":"07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91",
    "proto001-wikitext-articles-v2/wikitext2.dev.jsonl":"013deee580903b18f8360892026a7f64b5bd1a2abf187eaeccdf042697bb58ee",
}
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
DEV_SHA = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
TEACHER = "50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
INIT = "d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
SOURCE = {
    "run.py": "1bcb9a047b390c55e998bb0c485e9378231438809c9660cbd891947ff083aded",
    "budget.py": "d0b589c8c89557a0a1312e73429d4c6e8d18563a23d747ac8a5472dddaf0c373",
    "prepare_dev.py": "46bc2a54f09299c8e202138d09110458f8e197c09dab5f669134c44af014ef3c",
}
SPAN = {
    "reference": "ea1d977da8b1f103b8fa086c99d8fa8d480fc734",
    "excluded": {"wikitext2:dev:row3141":892,"wikitext2:dev:row3266":1447},
    "ids_sha256": "1f2953100b919c2b8f48279638821deaceb6f2005b01266d8c58bb060b9e0a5c",
    "owners_sha256": "e294def784c79ca283cd7a403d7d8a8ee053adbbdb4acb6668e00872886fd8dc",
    "owned_targets":115741,
}
ORDER = ("registered_trig_r1","ordinary_kd","candidate_trig_r1")
WEIGHTS = {"ordinary_kd":0,"registered_trig_r1":.025,"candidate_trig_r1":4}
CONTRASTS = (("candidate_trig_r1","ordinary_kd"),("registered_trig_r1","ordinary_kd"),
             ("candidate_trig_r1","registered_trig_r1"))
HEX = re.compile(r"^[0-9a-f]{64}$")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def digest(row, *, ensure_ascii=False):
    return sha256(json.dumps(row,ensure_ascii=ensure_ascii,sort_keys=True,separators=(",",":"),
                             allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def integer(value, expected):
    return type(value) is int and value == expected


def number(value):
    return type(value) in (int,float) and math.isfinite(value)


def close(a, b, absolute=0):
    return number(a) and number(b) and abs(a-b) <= max(absolute, 32*math.ulp(max(abs(a),abs(b))))


def owners(rows):
    return [(row["document_id"],i) for row in rows for i in range(1,row["owned_targets"]+1)]


def verify_plan(plan, witness):
    need(digest(plan,ensure_ascii=True)==PLAN_SHA,"Changed semantic compiled plan or input tape.")
    per_step=witness["steps"]
    fit=plan["workload"]["paired_endpoints"]["127"]
    need(witness["native_commit"]==plan["original_native_commit"]==NATIVE and
         witness["approved_seed"]==plan["seed"]==209837 and
         witness["fit_payload_sha256"]==plan["fit_payload_sha256"] and
         witness["tokenizer_sha256"]==plan["tokenizer_sha256"] and
         witness["native_tape_sha256"]==fit["window_tape_sha256"]==TAPE and
         len(per_step)==127 and [s["step"] for s in per_step]==list(range(1,128)) and
         sum(s["owned_targets"] for s in per_step)==fit["owned_train_targets"]==32976,
         "The fixed source, fit release, tokenization or tape differs.")
    for key, summary in (("batch_sha256","ordered_batch_digest_list_sha256"),
                         ("relation_sha256","ordered_relation_digest_list_sha256")):
        need(all(HEX.fullmatch(s[key]) for s in per_step) and digest([s[key] for s in per_step])==witness[summary],
             "The ordered fit or pair witness digest differs.")
    need(tuple(plan["arm_order"])==ORDER and plan["endpoints"]==[127] and
         plan["exact_attempted_update_cap"]==381 and plan["exact_evaluation_target_cap"]==354240 and
         plan["article_practical_band_nats"]==.02,
         "Three-arm experimental caps or order differ.")
    for arm, weight in WEIGHTS.items():
        row=plan["arms"][arm]
        need((row["temperature"],row["beta"],row["scale"],row["relation_coefficient"],row["seed"])==
             (2,.5,1,weight,209837) and (row["family"],row["slot"])==
             (("trig_r1",0) if weight else ("ordinary_kd",3)), "Unexpected native method recipe.")
    dev=plan["development"]
    rows=dev["articles"]
    ids=[row["document_id"] for row in rows]
    granted=owners(rows)
    need(len(ids)==len(set(ids))==len({r["source_group"] for r in rows})==28 and ids==sorted(ids) and
         all(r["tokenized_length"]==r["owned_targets"]+1 and r["owned_targets"]>0 for r in rows) and
         len(granted)==118080==dev["owned_targets"] and digest(granted)==dev["ownership_sha256"]==DEV_SHA and
         dev["same_group_overlaps_with_fit"]==0 and dev["official_test_accessed"] is False,
         "The validation identity is not the complete fixed 28-article ledger.")
    span=[r for r in rows if r["document_id"] not in SPAN["excluded"]]
    need({r["document_id"]:r["owned_targets"] for r in rows if r["document_id"] in SPAN["excluded"]}==SPAN["excluded"] and
         len(span)==26 and digest([r["document_id"] for r in span])==SPAN["ids_sha256"] and
         len(owners(span))==SPAN["owned_targets"] and digest(owners(span))==SPAN["owners_sha256"],
         "Predeclared span sensitivity identity differs.")
    return rows, span


def verify_custody(path, gate_sha):
    gate_path=path/"gate.json"
    need(sha(gate_path)==gate_sha,"Bound coordinator grant bytes differ.")
    gate, identity, provenance=(read(path/name) for name in ("gate.json","identity.json","provenance.json"))
    need(gate["status"]=="authorized" and gate["execution_id"]==identity["execution_id"]=="W2-LU1-R1" and
         identity["gate_sha256"]==gate_sha and
         gate["compiled_plan_sha256"]==identity["compiled_plan_sha256"]==PLAN_SHA and
         gate["registered_plan"]=={"mode":"weight","candidate_weight":4.0} and
         all(gate["source_sha256"].get(k)==value for k,value in SOURCE.items()) and
         gate["native_commit"]==identity["native_commit"]==NATIVE and
         gate["input_release"]==INPUT and gate["paid_compute"] is False and gate["protected_lanes"] is False and
         gate["expected_teacher_fp16_tensor_sha256"]==identity["model_teacher_sha256"]==TEACHER and
         gate["expected_student_initialization_sha256"]==INIT, "Native execution grant or identity differs.")
    src,runtime=provenance["source"],provenance["runtime"]
    need({name:row["sha256"] for name,row in src["input_members"].items()}==INPUT_FILES,
         "The seven pinned inputs differ from the original byte identities.")
    gpu=runtime["gpu"]
    for key in ("name","driver_version","memory.total","fingerprint_sha256"):
        need(gpu[key]==identity["device"][key]==gate["owner"]["gpu"][key],"Actual hardware differs from its custody grant.")
    need(gpu["machine_node_sha256"]==gate["owner"]["machine_node_sha256"] and src["base_commit"]==NATIVE and
         src["input_commit"]==INPUT and src["fit_only_modeling"] is True and
         runtime["tf32_matmul"] is False and runtime["tf32_cudnn"] is False and
         runtime["deterministic_algorithms"] is True,"Runtime numeric setup or data grant differs.")
    return gate,identity


def check_budget(history, gate_sha, gate, plan, witness, docs):
    limits=gate["limits"]
    need(limits["max_utility_updates"]==plan["exact_attempted_update_cap"]==381 and
         limits["max_evaluation_targets"]==plan["exact_evaluation_target_cap"]==354240, "Wrong dose grant.")
    expected_updates=[(arm,s["step"],s["owned_targets"]) for arm in ORDER for s in witness["steps"]]
    expected_docs=[(arm,127,row["document_id"],row["owned_targets"]) for arm in ORDER for row in docs]
    active, closed, times, updates, dev, actions, attempted_eval = None,set(),[],[],[],[],0
    for row in history:
        kind,seg=row["event"],row["segment"]
        need(row["gate_sha256"]==gate_sha,"Charge belongs to another grant.")
        if kind=="launch":
            need(active is None and seg not in closed and close(row["prior_charged_wall_s"],math.fsum(times),1e-8),
                 "Concurrent charge segment or missing carry-forward cost.")
            active=seg
            continue
        need(seg==active,"Out-of-order or unowned budget event.")
        if kind in ("exit","unclosed_segment_charge"):
            elapsed=row["elapsed_seconds"]
            need(number(elapsed) and elapsed>=0,"Invalid segment duration.")
            times.append(elapsed)
            if kind=="exit":
                need(close(row["total_charged_s"],math.fsum(times),.01) and row["attempted_updates"]==len(updates)
                     and row["evaluation_target_reserve"]==attempted_eval and row["exceeded_allocation"] is False,
                     "Terminal segment charge disagrees.")
            closed.add(seg)
            active=None
        elif kind=="update_attempt":
            need(integer(row["global_attempt"],len(updates)+1),"Missing or repeated optimizer attempt.")
            updates.append((row["arm"],row["logical_step"],row["expected_owned_targets"]))
            actions.append((row["arm"],kind))
        elif kind=="evaluation_attempt":
            attempted_eval+=row["owned_targets"]
            dev.append((row["arm"],row["logical_step"],row["doc_id"],row["owned_targets"]))
            actions.append((row["arm"],kind))
        else:
            raise ValueError(f"Unknown budget event {kind!r}.")
    expected_actions=[(arm,kind) for arm in ORDER for kind,n in
                      (("update_attempt",127),("evaluation_attempt",28)) for _ in range(n)]
    need(active is None and history[-1]["event"]=="exit" and history[-1]["status"]=="complete" and
         updates==expected_updates and dev==expected_docs and actions==expected_actions and
         math.fsum(times)<=limits["max_utility_wall_s"],"Whole-panel ordered train/evaluation charges or wall allocation differ.")
    return {"segments":len(closed),"charged_wall_s":math.fsum(times),"attempted_optimizer_updates":len(updates),
            "charged_eval_targets":attempted_eval}


def check_training(log, witness_steps, weight, global_start):
    need(len(log)==len(witness_steps),"Training trace omits an update.")
    total, active, rel_count, error, observed_pairs = 0,[],0,0,[]
    for i,(entry,expected) in enumerate(zip(log,witness_steps,strict=True),1):
        chunk=entry["values"]
        total+=expected["owned_targets"]
        need(integer(entry["step"],i) and integer(expected["step"],i) and
             integer(entry["charged_global_attempt"],global_start+i) and
             integer(entry["owned_so_far"],total) and integer(chunk["valid_targets"],expected["owned_targets"]) and
             chunk["optimizer_applied"] is True and all(number(chunk[k]) and chunk[k]>0 for k in ("scale_before","scale_after"))
             and chunk["scale_after"]>=chunk["scale_before"], "Changed step, token tape, or unapplied AMP update.")
        need(number(entry["wall_s"]) and entry["wall_s"]>=0, "Invalid step wall clock.")
        active.append(entry["wall_s"])
        relation=chunk["relation"]
        raw_loss=0.0
        if weight:
            need(isinstance(relation,dict),"Missing live relation receipt.")
            hashed=digest({k:relation[k] for k in ("keys","pairs","triples")})
            need(hashed==expected["relation_sha256"] and len(relation["pairs"])==expected["pair_occurrences"],
                 "Changed source token keys or ordered pair/tuple multiplicity.")
            observed_pairs.append(hashed)
            if expected["pair_occurrences"]:
                raw_loss=relation["raw_losses"]["relation"]
                need(number(raw_loss) and raw_loss>=0,"Invalid raw Huber loss.")
                rel_count+=1
            else:
                need(relation["raw_losses"]=={},"Relation loss has no available pairs.")
        else:
            need(relation is None,"Ordinary KD includes an unexpected relation.")
        ce,kd=chunk["task_ce_sum"],chunk["kd_sum"]
        need(number(ce) and ce>=0 and number(kd) and number(chunk["objective"]),"Nonfinite objective statistic.")
        objective=(.5*ce + .5*kd)/chunk["valid_targets"]+weight*raw_loss
        error=max(error,abs(chunk["objective"]-objective))
        need(close(chunk["objective"],objective,5e-6),"Logged objective differs from the locked KD plus relation weight.")
    return {"owned_fit_targets":total,"native_step_wall_s_sum":math.fsum(active),"applied_updates":len(log),
            "live_relation_updates":rel_count,"max_logged_objective_abs_difference":error,
            "ordered_relation_digest_list_sha256":digest(observed_pairs) if observed_pairs else None}


def check_article(row, spec, ledger_sha):
    n=spec["owned_targets"]
    doc=spec["document_id"]
    score=row["per_article"]
    total=score["total_nll"]
    local=digest([(doc,i) for i in range(1,n+1)])
    need(row["article_id"]==doc and row["dev_ids_sha256"]==ledger_sha and integer(score["valid_tokens"],n) and
         score["owned_key_sha256"]==local and score["nll_precision"]=="float64" and
         score["attention_execution"]=="independent right-padded public causal rows",
         "Missing or reordered article, or changed article owner identity.")
    need(number(total) and total>=0 and len(score["documents"])==1,"Invalid article sufficient statistic.")
    native=score["documents"][0]
    need(native["id"]==doc and integer(native["owned_targets"],n) and close(native["nll_sum"],total,1e-9) and
         close(score["mean_nll"],total/n) and close(score["perplexity"],math.exp(total/n)),
         "Article NLL, PPL or denominator does not match its native sufficient statistic.")
    return total


def statistics_for(totals, article_specs):
    n=sum(r["owned_targets"] for r in article_specs)
    total=math.fsum(totals)
    return {"owned_targets":n,"nll_sum":total,"mean_nll":total/n,"perplexity":math.exp(total/n)}


def verify_endpoint(endpoint, arm, docs, ledger_sha):
    need(endpoint["arm"]==arm and integer(endpoint["step"],127) and len(endpoint["articles"])==len(docs),
         "Missing, duplicate, or extra endpoint article.")
    totals=[check_article(row,spec,ledger_sha) for row,spec in zip(endpoint["articles"],docs,strict=True)]
    aggregate=statistics_for(totals,docs)
    need(integer(endpoint["owned_targets"],aggregate["owned_targets"]) and
         all(close(endpoint[k],aggregate[k]) for k in ("nll_sum","mean_nll","perplexity")),
         "Overall NLL must sum article NLL and divide by all owned targets.")
    return totals,aggregate


def practical_label(delta, left_mean, right_mean):
    band=.02
    if abs(abs(delta)-band)<=16*math.ulp(max(abs(left_mean),abs(right_mean))):
        return "inside_or_at_practical_band"
    if delta < -band:
        return "observed_material_benefit_for_left_this_seed"
    if delta > band:
        return "observed_material_harm_for_left_this_seed"
    return "inside_or_at_practical_band"


def compare(totals, docs, span, bootstrap_draws=None):
    reduced=[]
    n=[row["owned_targets"] for row in docs]
    N=sum(n)
    span_ids={r["document_id"] for r in span}
    use_span=[i for i,r in enumerate(docs) if r["document_id"] in span_ids]
    for left,right in CONTRASTS:
        difference=[a-b for a,b in zip(totals[left],totals[right],strict=True)]
        delta=math.fsum(difference)/N
        by_article=[d/k for d,k in zip(difference,n,strict=True)]
        loo=[math.fsum(d for j,d in enumerate(difference) if j!=i)/(N-n[i]) for i in range(len(n))]
        mean_left,mean_right=math.fsum(totals[left])/N,math.fsum(totals[right])/N
        span_n=sum(n[i] for i in use_span)
        span_diff=math.fsum(difference[i] for i in use_span)/span_n
        row={"left":left,"right":right,"primary":{"articles":len(docs),"owned_targets":N,"delta_nats_per_token":delta,
              "perplexity_ratio":math.exp(delta),"practical_label":practical_label(delta,mean_left,mean_right)},
              "span_sensitivity":{"articles":len(span),"owned_targets":span_n,"delta_nats_per_token":span_diff,
                                  "perplexity_ratio":math.exp(span_diff),"predeclared_reference":SPAN["reference"]},
              "median_article_delta_nats_per_token":statistics.median(by_article),
              "improved_articles":sum(d<0 for d in difference),"worsened_articles":sum(d>0 for d in difference),
              "tied_articles":sum(d==0 for d in difference),
              "leave_one_article_out_weighted_delta_range":[min(loo),max(loo)],
              "article_deltas":[{"article_id":r["document_id"],"owned_targets":n[i],"delta_nats_per_token":by_article[i],
                                 "nll_sum_difference":difference[i],"signed_contribution_to_pooled_delta":difference[i]/N,
                                 "leave_this_article_out_delta_nats_per_token":loo[i]} for i,r in enumerate(docs)]}
        if bootstrap_draws is not None:
            import numpy as np
            draws=np.asarray(difference)[bootstrap_draws].sum(1)/np.asarray(n)[bootstrap_draws].sum(1)
            row["conditional_article_bootstrap_95pct"]={
                "rng":"numpy PCG64","seed":219837,"draws":len(draws),
                "delta_nats_bounds":np.percentile(draws,[2.5,97.5]).tolist(),
                "scope":"fixed model seed; uniform whole-article resampling with pooled token weights",
            }
        reduced.append(row)
    return reduced


def audit(path, witness_path, expected_witness_sha, gate_sha, include_bootstrap, require_checkpoints):
    witness=read(witness_path)
    need(sha(witness_path)==expected_witness_sha, "Pre-scoring tape witness bytes differ.")
    plan=read(path/"compiled-plan.json")
    docs,span=verify_plan(plan,witness)
    gate,identity=verify_custody(path,gate_sha)
    budgets=check_budget(read_lines(path/"budget.jsonl"),gate_sha,gate,plan,witness,docs)
    completion=read(path/"latest-run-status.json")
    need(completion["status"]=="complete" and completion["gate_sha256"]==gate_sha and completion["seed"]==209837 and
         tuple(arm["arm"] for arm in completion["arms"])==ORDER,"Missing or nonterminal three-arm panel.")
    totals, summaries, receipt_hashes={},{},{}
    def record_hash(file):
        receipt_hashes[file.relative_to(path).as_posix()]=sha(file)
    for name in ("compiled-plan.json","gate.json","identity.json","provenance.json","budget.jsonl","latest-run-status.json"):
        record_hash(path/name)
    for index,done in enumerate(completion["arms"]):
        arm=done["arm"]
        root=path/arm
        final=root/"complete.json"
        endpoint_file=root/"endpoint-0127.json"
        log=root/"optimizer-steps.jsonl"
        need(read(final)==done and len(done["endpoints"])==1 and read(endpoint_file)==done["endpoints"][0] and
             integer(done["applied_updates"],127) and integer(done["owned_training_targets"],32976) and
             done["initialization_sha256"]==INIT and HEX.fullmatch(done["checkpoint_sha256"]) and
             HEX.fullmatch(done["student_tensor_sha256"]) and done["student_tensor_sha256"]!=INIT,
             "Terminal checkpoint or receipt identity differs.")
        training=check_training(read_lines(log),witness["steps"],WEIGHTS[arm],index*127)
        if WEIGHTS[arm]:
            need(training["ordered_relation_digest_list_sha256"]==witness["ordered_relation_digest_list_sha256"],
                 "Whole paired relation trace failed its input/tuple digest.")
        endpoint=done["endpoints"][0]
        totals[arm], aggregate=verify_endpoint(endpoint,arm,docs,DEV_SHA)
        sidecars=list(sorted((root/"dev-step-0127").glob("article-*.json")))
        need([s.name for s in sidecars]==[f"article-{i:02d}.json" for i in range(28)],
             "Native sidecar article files have an omission or extra slot.")
        for file,row in zip(sidecars,endpoint["articles"],strict=True):
            need(read(file)==row,"Article sidecar differs from terminal endpoint.")
            record_hash(file)
        for file in (final,endpoint_file,log):
            record_hash(file)
        checkpoint=root/"student.latest.pt"
        bytes_checked=checkpoint.is_file()
        if bytes_checked:
            record_hash(checkpoint)
            need(receipt_hashes[checkpoint.relative_to(path).as_posix()]==done["checkpoint_sha256"],"Checkpoint bytes differ.")
        else:
            need(not require_checkpoints,"A required checkpoint archive is absent.")
        summaries[arm]={**aggregate,"training":training,"lambda":WEIGHTS[arm],
                        "terminal_checkpoint_sha256":done["checkpoint_sha256"],"checkpoint_archive_bytes_checked":bytes_checked}
    draws=None
    if include_bootstrap:
        import numpy as np
        draws=np.random.Generator(np.random.PCG64(219837)).integers(0,len(docs),size=(10_000,len(docs)))
    contrasts=compare(totals,docs,span,draws)
    native_pairs=completion["pair_outcomes"]
    need([(r["step"],r["arm"]) for r in native_pairs]==[(127,"registered_trig_r1"),(127,"candidate_trig_r1")],
         "Runner's terminal signed effects have a different scope.")
    by_pair={(r["left"],r["right"]):r["primary"]["delta_nats_per_token"] for r in contrasts}
    for raw,left,right in ((native_pairs[0]["arm_minus_kd_nats"],"registered_trig_r1","ordinary_kd"),
                           (native_pairs[1]["arm_minus_kd_nats"],"candidate_trig_r1","ordinary_kd"),
                           (native_pairs[1]["arm_minus_registered_trig_r1_nats"],"candidate_trig_r1","registered_trig_r1")):
        need(close(raw,by_pair[left,right],32*math.ulp(max(summaries[left]["mean_nll"],summaries[right]["mean_nll"]))),
             "Runner's pair differences do not agree with recomputed per-article sums.")
    return {"execution_id":"W2-LU1-R1","scientific_scope":"one seed and a paired development population",
            "fold":"released WikiText-2 official-validation complement of M1",
            "status":"receipt_arithmetic_and_ownership_verified","seed":209837,"device":identity["device"],
            "gate_sha256":gate_sha,"plan_sha256":PLAN_SHA,"input_release":INPUT,"native_commit":NATIVE,
            "fit_tape_sha256":TAPE,"ordered_fit_window_digests_sha256":witness["ordered_batch_digest_list_sha256"],
            "ordered_relation_identity_sha256":witness["ordered_relation_digest_list_sha256"],"dev_ownership_sha256":DEV_SHA,
            "actual_input_scope":"fit window sequence attested by fixed plan and checked counts; R1 first-row token and tuple identity verified directly in logs",
            "budget":budgets,"arms":summaries,"comparisons":contrasts,"native_receipt_file_sha256":receipt_hashes,
            "checkpoint_tensor_loading_performed":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--gate-sha256",required=True,help="Exact positively authorized gate byte SHA")
    p.add_argument("--output",type=Path,help="New output file, outside the native run directory")
    p.add_argument("--bootstrap",action="store_true",help="Optional predeclared NumPy PCG64 whole-article interval")
    p.add_argument("--require-checkpoints",action="store_true")
    args=p.parse_args()
    if args.output and args.output.resolve().is_relative_to(args.run_dir.resolve()):
        p.error("Keep the audit output outside the immutable native run directory.")
    witness_path=HERE/"training-witness.json"
    report=audit(args.run_dir,witness_path,WITNESS_SHA,args.gate_sha256,args.bootstrap,args.require_checkpoints)
    body=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf8",newline="\n") as file:
            file.write(body)
    else:
        print(body,end="")


if __name__=="__main__":
    main()
