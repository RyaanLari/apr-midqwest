"""Review the byte-preserving one-process recovery return without model or scoring calls."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import random
import subprocess
import unicodedata
import zipfile

from tokenizers import Tokenizer
from compare_endpoint import compare
from native_fit import audit
from partial import PEER, read as original
from recovery_journal import attempts
from utility_reader import digest

EXECUTION="W2-MINILM1-RECOVERY-R1"
LAUNCH="75de216f64e19577451fac0e17609762f69f2b9e:handoff/language-minilm-v1/RECOVERY-GATE-R2.json"
EXPECTED_TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"


def get(spec):
    return subprocess.check_output(["git","show",spec])


def batches(root):
    payload=(root/"artifacts/proto001-wikitext-articles-v2/wikitext2.train.jsonl").read_bytes()
    assert sha256(payload).hexdigest()=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    token_path=root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"
    assert sha256(token_path.read_bytes()).hexdigest()=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    tokenizer=Tokenizer.from_file(str(token_path))
    docs={r["document_id"]:r["text"] for r in map(json.loads,payload.splitlines())}
    order=sorted(docs)
    rng=random.Random(16530217548286267889)
    rng.shuffle(order)
    windows=[]
    for key in order:
        ids=tokenizer.encode(unicodedata.normalize("NFC",docs[key].replace("\r\n","\n").replace("\r","\n")),add_special_tokens=False).ids
        first=1
        for stop in range(128,len(ids)+64+128,64):
            end=min(len(ids),stop)
            if first>=end:
                break
            start=max(0,end-128)
            windows.append({"epoch":0,"document_id":key,"start":start,"end":end,"first_owned":first,
                            "input_token_ids_sha256":digest(ids[start:end])})
            first=end
            if len(windows)==508:
                break
        if len(windows)==508:
            break
    groups=[windows[j:j+4] for j in range(0,len(windows),4)]
    assert len(groups)==127 and digest(groups)==EXPECTED_TAPE
    return [digest(g) for g in groups]


def examine(root, archive_bytes):
    with zipfile.ZipFile(io.BytesIO(original("native-analysis.zip"))) as old:
        old_rows=[json.loads(v) for v in old.read("W2-MINILM1/causal_minilm/optimizer-steps.jsonl").splitlines()]
        calibration=json.loads(old.read("W2-MINILM1/calibration.json"))
        scientific_gate=json.loads(old.read("W2-MINILM1/gate.json"))
    gate_bytes=get(LAUNCH)
    admitted=json.loads(gate_bytes)
    gate_sha=sha256(gate_bytes).hexdigest()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as z:
        names=z.namelist()
        assert len(names)==len(set(names))
        def raw(suffix):
            candidates=[n for n in names if n==suffix or n.endswith("/"+suffix)]
            preferred=[n for n in candidates if EXECUTION+"/" in n]
            result=preferred or candidates
            if len(result)!=1:
                raise ValueError(f"Expected a unique native {suffix}, found {result}")
            return z.read(result[0])
        def data(suffix):
            return json.loads(raw(suffix))
        def journal(suffix):
            return list(map(json.loads,raw(suffix).splitlines()))
        assert raw("gate.json")==gate_bytes
        origin=data("restored-anchor.json")
        assert origin["step"]==32 and origin["owned_targets"]==8365
        assert origin["original_checkpoint_sha256"]==admitted["original_sha256"]["causal_minilm/student.latest.pt"]
        assert origin["adam_step_counters"]==[32]*76 and origin["amp_state"]["scale"]==65536
        ident=data("identity.json")
        assert ident["gate_sha256"]==gate_sha and ident["fit_tape_sha256"]==EXPECTED_TAPE
        assert ident["frozen_device_coefficient"]==calibration["coefficient"]==.10037147926393204
        assert ident["original_identity_sha256"]==admitted["original_sha256"]["identity.json"]
        endpoint=data("causal_minilm/endpoint-0127.json")
        completed=data("causal_minilm/complete.json")
        latest=data("latest-run-status.json")
        assert latest["status"]=="complete" and latest["arm"]==completed and latest["gate_sha256"]==gate_sha
        assert completed["endpoints"]==[endpoint] and completed["owned_training_targets"]==32976 and completed["applied_updates"]==127
        assert completed["initialization_sha256"]==calibration["init_sha256"] and completed["arm"]==endpoint["arm"]=="causal_minilm"
        assert latest["additional_calibration_anchors"]==0 and latest["frozen_coefficient"]==calibration["coefficient"]
        history=journal("recovery-attempts.jsonl")
        ledger=journal("budget.jsonl")
        final=journal("causal_minilm/optimizer-steps.jsonl")
        assert ledger[0]["event"]=="launch" and ledger[-1]["event"]=="exit" and ledger[-1]["status"]=="complete"
        assert all(l["gate_sha256"]==gate_sha for l in ledger)
        assert all(l["segment"]==ledger[0]["segment"] for l in ledger)
        assert ledger[-1]["attempted_updates"]==len(history) and not ledger[-1]["exceeded_allocation"]
        assert 0<ledger[-1]["total_charged_s"]<=admitted["limits"]["max_utility_wall_s"]
        official=attempts(root,old_rows,history,ledger,final_rows=final)
        assert latest["optimizer_and_token_accounting"]["physical_fit_attempts_total"]==official["physical_fit_attempts_all_invocations"]
        assert latest["optimizer_and_token_accounting"]["physical_fit_target_presentations_total"]==official["physical_fit_target_presentations_all_invocations"]
        per_batch=batches(root)
        assert all(r["batch_sha256"]==per_batch[r["logical_step"]-1] for r in history)
        assert [a["batch_input_sha256"] for a in calibration["anchors"]]==per_batch[:4]
        r45=data("restored-step45.json")
        assert r45["owned_targets"]==11723 and r45["adam_step_counters"]==[45]*76
        assert r45["amp_state"]["scale"]==65536 and r45["amp_state"]["_growth_tracker"]==45
        witness=official["step46_model_and_adam_trace"][0]
        assert witness["model_before"]==r45["model_sha256"] and witness["adam_before"]==r45["adam_state_sha256"]
        assert witness["rng_before"]==r45["rng_sha256"]
        has_articles=[n for n in names if "/dev-step-0127/article-" in n]
        if has_articles:
            assert len(has_articles)==28
            for i,entry in enumerate(endpoint["articles"]):
                assert data(f"causal_minilm/dev-step-0127/article-{i:02}.json")==entry
        evaluations=[r for r in ledger if r["event"]=="evaluation_attempt"]
        assert len(evaluations)==28 and sum(r["owned_targets"] for r in evaluations)==118080
        for q,article in zip(evaluations,endpoint["articles"],strict=True):
            assert q["logical_step"]==127 and q["doc_id"]==article["article_id"]
            assert q["arm"]=="causal_minilm" and q["owned_targets"]==article["per_article"]["valid_tokens"]
        assert admitted["limits"]["max_utility_updates"]==103
        fit=audit(root,scientific_gate,calibration,final)
        return {"archive_sha256":sha256(archive_bytes).hexdigest(),"archive_members":len(names),
                "gate_sha256":gate_sha,"frozen_original_prefix":PEER.split(":")[0],"step32":origin,"step45":r45,
                "fit_summary":fit,"physical_and_logical_accounting":official,"recovery_native_clock":ledger[-1]["total_charged_s"],
                "native_root_invocation_wall_s":latest["whole_invocation_wall_s"],"received_original_article_files":len(has_articles),
                "checkpoint_sha256":completed["checkpoint_sha256"],"student_tensor_sha256":completed["student_tensor_sha256"],
                "endpoint_sha256":sha256(raw("causal_minilm/endpoint-0127.json")).hexdigest(),
                "statistics":compare(endpoint)}



def delivery(spec, raw_zip, numerical):
    from compare_endpoint import CUSTODY, SENSITIVITY, UTILITY, BASE_PATH, contrast, totals
    from datetime import datetime

    def descriptor(raw):
        return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}

    prefix = spec.rsplit("/", 1)[0] + "/"
    load = lambda path: json.loads(get(prefix + path))
    complete = load("COMPLETE.json")
    for path, expected in complete["payload"].items():
        assert descriptor(get(prefix + path)) == expected
    manifest = load("NATIVE-RECOVERY.json")
    assert descriptor(raw_zip) == {"bytes": manifest["archive_bytes"], "sha256": manifest["archive_sha256"]}
    source_inventory = load("evidence/native-raw-sha256.json")
    peer = load("RETURN.json")
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as z:
        assert set(z.namelist()) == set(manifest["members"])
        assert len(z.namelist()) == manifest["member_count"]
        for name in z.namelist():
            d = descriptor(z.read(name))
            assert manifest["members"][name] == d
            alias = name.replace(EXECUTION + "-supervisor/", "supervisor/")
            assert source_inventory[alias] == d
        observer = json.loads(z.read(EXECUTION + "-supervisor/observer.json"))
        endpoint = json.loads(z.read(EXECUTION + "/causal_minilm/endpoint-0127.json"))
        retry_rows = list(map(json.loads,z.read(EXECUTION + "/recovery-attempts.jsonl").splitlines()))
    with zipfile.ZipFile(io.BytesIO(original("native-analysis.zip"))) as prior:
        first = json.loads(prior.read("W2-MINILM1-supervisor/observer.json"))
    for monitor, expected_exit in [(first, 1), (observer, 0)]:
        assert monitor["exit_code"] == expected_exit and monitor["job_active_processes_at_exit"] == 0
        wall = (datetime.fromisoformat(monitor["finished_utc"]) - datetime.fromisoformat(monitor["started_utc"])).total_seconds()
        # Wall-clock timestamps and monotonic counters come from different clocks on the worker.
        assert abs(wall - monitor["elapsed_process_s"]) <= .1
    assert observer["original_and_snapshot_unchanged_after"] and not observer["hard_timeout"]
    assert not observer["metered_limit_failure"] and observer["prior_recovery_invocations"] == 0
    assert observer["gate_sha256"] == numerical["gate_sha256"]
    assert observer["runner_sha256"] == "9dd61114aa06dc5fd45876329eb4c85679398845c20c2222fc26bf0ebdb31085"
    assert 0 < observer["elapsed_process_s"] <= observer["wall_cap_s"]
    assert first["elapsed_process_s"] + observer["elapsed_process_s"] == peer["both_process_wall_s"]
    accounting = numerical["physical_and_logical_accounting"]
    sm = observer["native_meter"]
    assert [sm[k] for k in ("attempts","applications","new_updates","skips","replay_applications")] == [
        accounting["actual_recovery_attempts"], accounting["actual_recovery_attempts"] - accounting["actual_recovery_skips"],
        accounting["new_scientific_applies"], accounting["actual_recovery_skips"], accounting["replayed_old_successful_steps"]]
    assert sm["charged_fit_presentations"] == sum(q["native_physical_presentation_targets"] for q in retry_rows)
    assert sm["eval_charged_targets"] == 118080
    assert [c["sha256"] for c in peer["retained_checkpoints"]] == [
        source_inventory[EXECUTION + "/causal_minilm/" + name]["sha256"]
        for name in ("reconstructed-step-0045.pt", "student.latest.pt")]
    assert peer["retained_checkpoints"][-1]["sha256"] == numerical["checkpoint_sha256"]
    custody = json.loads(get(CUSTODY))
    spans = json.loads(get(SENSITIVITY))
    owners = {q["document_id"]: q["owned_targets"] for q in custody["cases"]}
    mini = totals(endpoint, custody)
    low = totals(json.loads(get(f"{UTILITY}:{BASE_PATH}/registered_trig_r1/endpoint-0127.json")), custody)
    extra = {
        "primary_population": contrast(list(owners), owners, mini, low),
        "span_sensitivity": contrast(spans["ordered_sensitivity_ids"], owners, mini, low, False)}
    return {"verified_return_files":len(complete["payload"]), "verified_original_recovery_members":len(manifest["members"]),
            "original_outer_seconds":first["elapsed_process_s"], "recovery_outer_seconds":observer["elapsed_process_s"],
            "both_outer_seconds":peer["both_process_wall_s"], "recovery_native_meter":sm,
            "checkpoints_remote_digests": [c["sha256"] for c in peer["retained_checkpoints"]],
            "minilm_minus_registered_r1_context":extra}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("canonical_repo",type=Path)
    p.add_argument("private_git_archive")
    p.add_argument("output",type=Path)
    args=p.parse_args()
    raw_zip=get(args.private_git_archive)
    result=examine(args.canonical_repo,raw_zip)
    result["authenticated_delivery"]=delivery(args.private_git_archive,raw_zip,result)
    args.output.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
