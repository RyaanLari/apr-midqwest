"""Score one registered training endpoint on its signed development corpus only."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from recipe import P, ROOT, encoded, immutable, sha
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT))
from workstreams.reproduction.rep002.prepare import census, source_rows
from scripts.run_language_distillation import verified_sources
from qrkd.comparative_language import windows_for
from qrkd.comparative_language_train import evaluate
from qrkd.language_eval import canonical_text


def score_docs(model, dataset, aliases, tokenizer, pad):
    multiplicity = Counter(r["representative"] for r in aliases if r["representative"] is not None)
    reps = {r["id"]: r for r in aliases if r["id"] == r["representative"]}
    by_id = {}
    key_hash = hashlib.sha256()
    for row in source_rows(dataset):
        doc = row["document_id"]
        if doc not in reps:
            continue
        text = canonical_text(row["text"])
        if hashlib.sha256(text.encode()).hexdigest() != reps[doc]["text_sha256"]:
            raise ValueError("Representative content changed")
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) != reps[doc]["tokens"]:
            raise ValueError("Representative token count differs")
        keys = [(doc, p) for p in range(1, len(ids))]
        key_hash.update(encoded([doc, 1, len(ids)]))
        if keys:
            windows = list(windows_for(doc, ids, 0, P["base_config"]["context"], P["base_config"]["stride"]))
            result = evaluate(model, windows, keys, pad, P["base_config"]["tile_tokens"], microbatch_rows=1)
            total = result["total_nll"]
        else:
            total = 0.
        by_id[doc] = {"targets": len(keys), "nll_sum": total, "physical_multiplicity": multiplicity[doc]}
    if set(by_id) != set(reps):
        raise ValueError("Unvisited representative")
    res = {}
    for name in ("unique", "physical"):
        def weight(r):
            return 1 if name == "unique" else r["physical_multiplicity"]
        count = sum(r["targets"]*weight(r) for r in by_id.values())
        total = math.fsum(r["nll_sum"]*weight(r) for r in by_id.values())
        res[name] = {"owned_targets": count, "nll_sum": total, "nll": total/count, "ppl": math.exp(total/count)}
    return {"metrics": res, "representatives": by_id, "owned_key_sha256": key_hash.hexdigest()}


def main():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--corpus", choices=P["corpus_order"], required=True)
    parser.add_argument("--fit", type=Path, help="Completed format-1 student directory; omit for frozen teacher")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    spec = P["datasets"][args.corpus]
    modeldir = args.canonical/P["teacher"]["relative_model"]
    directory = args.canonical/spec["source"]
    _, tokenizer, identity = verified_sources(modeldir, directory, args.corpus)
    dataset = directory/spec["development"]
    if sha(dataset) != spec["development_sha256"]:
        raise ValueError("Unauthorized development file digest")
    aliases = census(dataset, "validation", tokenizer)
    public = GPT2Config.from_pretrained(modeldir, local_files_only=True)
    if args.fit:
        receipt = json.loads((args.fit/"completed.json").read_bytes())
        cp = args.fit/"checkpoint.pt"
        cp_hash = sha(cp)
        if receipt["checkpoint_sha256"] != cp_hash or receipt["after_cursor"]["epoch"] != P["base_config"]["epochs"]:
            raise ValueError("Unverified completed student")
        saved = torch.load(cp, weights_only=True, map_location="cpu", mmap=True)
        cfg = saved["identity"]["config"]
        if cfg["corpus"] != args.corpus or saved["identity"]["corpus_sha256"] != spec["train_sha256"]:
            raise ValueError("Corpus mismatch")

        from recipe import jobs
        registered = {k:v for k,a,v in jobs()}
        if registered.get(receipt["id"]) != cfg:
            raise ValueError("Unregistered endpoint")
        settings = GPT2Config(vocab_size=public.vocab_size, n_positions=cfg["positions"], n_layer=cfg["student_layers"],
            n_embd=cfg["student_width"], n_head=cfg["student_heads"], use_cache=False,
            bos_token_id=public.bos_token_id, eos_token_id=public.eos_token_id,
            resid_pdrop=cfg["dropout"], embd_pdrop=cfg["dropout"], attn_pdrop=cfg["dropout"])
        settings._attn_implementation = "sdpa"
        model = GPT2LMHeadModel(settings)
        model.load_state_dict(saved["student"])
        endpoint = receipt["id"]
    else:
        cp_hash = P["teacher"]["weight_sha256"]
        model = GPT2LMHeadModel.from_pretrained(modeldir, local_files_only=True, use_safetensors=True,
                                              torch_dtype=torch.float32, attn_implementation="sdpa")
        endpoint = "public-teacher"
    torch.set_num_threads(1)
    with torch.inference_mode():
        result = score_docs(model.float().to(args.device).eval(), dataset, aliases, tokenizer, public.eos_token_id)
    if result["metrics"]["unique"]["owned_targets"] != spec["development_targets"]:
        raise ValueError("Incomplete development target set")
    immutable(args.output, {**result, "endpoint": endpoint, "checkpoint_sha256": cp_hash,
                            "corpus": args.corpus, "input": identity, "development_sha256": sha(dataset),
                            "source_aliases_sha256": hashlib.sha256(encoded(aliases)).hexdigest(),
                            "split": "development", "official_rows": 0, "device": args.device})


if __name__ == "__main__":
    main()
