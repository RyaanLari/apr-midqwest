"""Replay signed M1 training tapes and project cache traffic without executing a model."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PRODUCER = "037c7d28930d39605666e6dfc116ebbc6d56332b"
REVIEW = "3719c1d61fd13009a53454e98c65ee8caaffc2b8"
NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
CPU = "75654e5"
RUN = "wikitext2-4080-four-v1-gtx1650-fallback-r1"
SOURCES = {}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(x):
    return sha(json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def blob(ref, path):
    raw = subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=REPO)
    SOURCES[f"{ref}:{path}"] = sha(raw)
    return raw


def checked(path, expected):
    raw = path.read_bytes()
    assert sha(raw) == expected, path.name
    SOURCES[path.name if path.name != "progress.jsonl" else path.parent.name + "/progress.jsonl"] = expected
    return raw


def plan(documents, spec, seed):
    order = sorted(documents)
    key = int(digest([spec["study_id"], seed, "batch-order", 0])[:16], 16)
    random.Random(key).shuffle(order)
    batches, pending, tokens = [], [], 0
    for doc in order:
        ids = documents[doc]
        first = 1
        while first < len(ids):
            end = min(len(ids), 128 if first == 1 else first + 64)
            start = max(0, end - 128)
            pending.append(dict(epoch=0, document_id=doc, start=start, end=end, first_owned=first,
                                input_token_ids_sha256=digest(ids[start:end])))
            first = end
            if len(pending) == 4:
                batches.append(pending)
                tokens += sum(x["end"] - x["first_owned"] for x in pending)
                pending = []
                if tokens >= 32768:
                    return batches
    raise ValueError("Dose not reached")


def relation(batch, docs):
    row = batch[0]
    doc, start, end, first = (row[k] for k in ("document_id", "start", "end", "first_owned"))
    positions = list(range(first - 1, end - 1))
    if len(positions) >= 4:
        defaults = [start + 1, start + (end-start)//3, start + 2*(end-start)//3, end-2]
        positions = defaults if defaults[0] >= first-1 and len(set(defaults)) == 4 else [
            positions[i*(len(positions)-1)//3] for i in range(4)]
    assert all(first-1 <= p < end-1 for p in positions)
    pairs = [[i, j] for i,j in ((0,1),(1,2),(0,1),(2,3)) if j < len(positions)]
    return {"keys": [dict(sample_id=f"0/{doc}/{start}-{end}", document_id=doc,
                          offset=p, token_id=docs[doc][p]) for p in positions], "pairs": pairs}


def lifetime(visits, bytes_by_key):
    left = Counter(visits)
    live = set()
    cold = set()
    cur = high = hits = hit_bytes = 0
    for key in visits:
        if key in live:
            hits += 1
            hit_bytes += bytes_by_key[key]
        else:
            assert key not in cold
            cold.add(key)
            live.add(key)
            cur += bytes_by_key[key]
            high = max(high, cur)
        left[key] -= 1
        if not left[key]:
            live.remove(key)
            cur -= bytes_by_key[key]
    assert not live and cur == 0
    return dict(cold_keys=len(cold), subsequent_hits=hits, writes_bytes=sum(bytes_by_key.values()),
                hit_reads_bytes=hit_bytes, first_to_last_peak_bytes=high,
                offline_reads_bytes=sum(bytes_by_key[k] for k in visits),
                min_total_disk_s_at_500_MBps_write_through=(sum(bytes_by_key.values())+hit_bytes)/500e6)


def calculate(canonical):
    independent = json.loads(blob(REVIEW, "workstreams/reviewer/milestone1/gtx_final_inspector.json"))
    signature = json.loads(blob(REVIEW, "workstreams/reviewer/milestone1/FINAL_REVIEW.json"))
    assert SOURCES[REVIEW+":workstreams/reviewer/milestone1/gtx_final_inspector.json"] == signature["numeric_artifact"]["sha256"]
    reference = json.loads(blob(REVIEW, "workstreams/reviewer/milestone1/input_reference.json"))
    relation_ref = json.loads(blob(REVIEW, "workstreams/reviewer/milestone1/relation_schedule.json"))
    spec = json.loads(blob(NATIVE, "configs/experiments/base002_registration.json"))
    for path in ("comparative_language_train", "comparative_language_jobs", "language_training",
                 "comparative_language", "comparative_relations", "baselines"):
        blob(NATIVE, f"src/qrkd/{path}.py")
    blob(PRODUCER, "workstreams/experiments/milestone1/GTX_FALLBACK_RESULT.md")
    cpu_checked = json.loads(blob(CPU, "workstreams/reproduction/language_cache_review/results.json"))
    cpu_measured = json.loads(blob("d03b53f41e379ddaba4e7d7b8bf7d918f198edbe",
                                   "workstreams/quantum_extensions/language_teacher_cache/summary.json"))
    native = spec["native_training"]["language"]
    assert tuple(native[k] for k in ("logical_rows","microbatch_rows","train_context","train_stride",
                                     "head_tile_tokens","owned_train_token_floor","dropout")) == (4,1,128,64,8,32768,0)
    base = canonical/"artifacts"
    tok_path = base/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"
    tokenizer = Tokenizer.from_str(checked(tok_path, reference["tokenizer_sha256"]).decode())
    assert tokenizer.get_vocab_size() == 50257
    rows = checked(base/"proto001-wikitext-articles-v2/wikitext2.train.jsonl", reference["w2_train_payload"])
    documents = {}
    for line in rows.splitlines():
        row = json.loads(line)
        assert row["split"] == "train" and row["document_id"] not in documents
        words = unicodedata.normalize("NFC", row["text"].replace("\r\n", "\n").replace("\r", "\n"))
        documents[row["document_id"]] = tokenizer.encode(words, add_special_tokens=False).ids

    plans, seeds, physical, timing = {}, {}, {}, []
    relation_receipts = {}
    for seed in (104729, 104759):
        b = plan(documents, spec, seed)
        rg = [relation(batch, documents) for batch in b]
        signed = reference["schedules"][str(seed)]
        own = [sum(r["end"]-r["first_owned"] for r in batch) for batch in b]
        assert digest(b) == signed["tape_sha256"] and own == signed["per_update_targets"]
        assert digest(rg) == relation_ref[str(seed)]["key_pair_tape_sha256"]
        relations = sum(len(k["pairs"]) for k in rg)
        assert relations == relation_ref[str(seed)]["pair_occurrences"]
        for batch in b:
            for r in batch:
                physical[digest(r)] = (r["end"]-r["start"],r["end"]-r["first_owned"])
        plans[seed] = [digest(r) for batch in b for r in batch]
        assert len(set(plans[seed])) == len(plans[seed]) == 508
        seeds[seed] = dict(tape_sha256=digest(b), ordered_microbatch_digest=digest(plans[seed]),
                           logical_steps=len(b), physical_micros=len(plans[seed]), owned=sum(own),
                           forwarded_positions=sum(physical[k][0] for k in plans[seed]),
                           first_row_relation_anchors=sum(len(k["keys"]) for k in rg),
                           pair_occurrences=relations)
        relation_receipts[seed] = rg

    streams = []
    for c in independent["cells"]:
        seed = c["seed"]
        assert c["train_tape"] == seeds[seed]["tape_sha256"] and c["teacher"] == reference["teacher_fp16_state_sha256"]
        streams += plans[seed]
        family = c["method"]
        slot = 3 if family == "ordinary_kd" else 0
        job = f"trial__development__{family}__s{slot}__{seed}"
        progress = checked(base/RUN/"trial"/job/"progress.jsonl", c["progress_sha256"])
        steps = [json.loads(line) for line in progress.splitlines()]
        assert [x["step"] for x in steps] == list(range(1,128))
        assert [x["result"]["valid_targets"] for x in steps] == reference["schedules"][str(seed)]["per_update_targets"]
        assert all(x["result"]["optimizer_applied"] for x in steps)
        if family == "trig_r1":
            assert all(x["result"]["relation"]["keys"] == r["keys"] and x["result"]["relation"]["pairs"] == r["pairs"]
                       for x,r in zip(steps,relation_receipts[seed],strict=True))
        else:
            assert all(x["result"]["relation"] is None for x in steps)
        last = steps[-1]
        assert last["owned_tokens_so_far"] == seeds[seed]["owned"]
        timing.append(dict(seed=seed, arm=family, applied_updates=127, train_targets=last["owned_tokens_so_far"],
                           fit_to_last_checkpoint_s=last["active_wall_s"], owned_targets_per_s=last["owned_tokens_so_far"]/last["active_wall_s"],
                           checkpoint_writes=sum(x["checkpoint_written"] for x in steps)))
    assert [(r["seed"],r["arm"]) for r in timing] == [(s,a) for s in seeds for a in ("ordinary_kd","trig_r1")]
    hits = Counter(streams)
    assert set(hits.values()) <= {2,4}
    shared = set(plans[104729]) & set(plans[104759])
    choices = {}
    for name,width,index in (("full_hidden",768,0),("owned_hidden",768,1),("owned_logits",50257,1)):
        choices[name] = {str(bits):lifetime(streams,{k:pos[index]*width*(bits//8) for k,pos in physical.items()}) for bits in (16,32)}
    secs = sum(r["fit_to_last_checkpoint_s"] for r in timing)
    cnt = sum(r["train_targets"] for r in timing)
    return dict(schema="EFF-LM-01-CACHE-v1", verified_refs=dict(producer=PRODUCER,review=REVIEW,source=NATIVE,
                cache_review=subprocess.check_output(["git","rev-parse",CPU],cwd=REPO,text=True).strip()),
                source_sha256=SOURCES, seed_tapes=seeds, forward_visits=len(streams),unique_physical_keys=len(physical),
                physical_keys_shared_across_seeds=len(shared), unique_full_positions=sum(x[0] for x in physical.values()),
                unique_owned_positions=sum(x[1] for x in physical.values()),total_owned_occurrences=cnt,
                key_visit_histogram=dict(Counter(hits.values())), full_position_visits=sum(physical[k][0] for k in streams),
                projected_payload=choices,relation_sidecar_bytes_fp32=4*sum(s["pair_occurrences"] for s in seeds.values()),
                timing=timing, fit_clock_total_s=secs,fit_throughput_owned_per_s=cnt/secs,
                hypothetical_additional_127_steps_per_arm_s=secs, long_dose_additional_updates=508,
                cpu_measured={k:cpu_measured[k] for k in ("actual_serialized_bytes","actual_median_file_read_s",
                       "actual_median_verified_service_s","cold_cache_exclusive_s")},
                cpu_review=cpu_checked["original_timing"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = calculate(a.canonical.resolve())
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8",newline="\n")
