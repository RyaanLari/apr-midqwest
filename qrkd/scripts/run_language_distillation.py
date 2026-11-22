"""Run a bounded, restartable training-only GPT-2 distillation segment."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel
from qrkd.cli import sha256
from qrkd.language_training import TrainConfig, TrainDocuments, run_segment, seed_run

ACQUISITION_SHA = "8191551dfc12762b09dbb6167920b2f503e96e02c01f1df120a9182863556a76"
LANGUAGE_SHA = "a28404a9536be2cc4cee6e390dd6e7e0aac74d76a30fc01837f3cfdea21a50d1"


def verified_sources(model, language, corpus):
    acquisition = model.parent / "acquisition.json"
    metadata = language / "manifest.json"
    if sha256(acquisition) != ACQUISITION_SHA:
        raise ValueError("Model acquisition manifest differs from the retained SPEC-002 source")
    manifest_sha = sha256(metadata)
    a, m = (json.loads(p.read_text(encoding="utf-8-sig")) for p in (acquisition, metadata))
    for name, expected in a["files"].items():
        p = model / name
        if p.stat().st_size != expected["bytes"] or sha256(p) != expected["sha256"]:
            raise ValueError(f"Model/tokenizer hash mismatch: {name}")
    if manifest_sha == LANGUAGE_SHA:
        desc = m["corpora"][corpus]
        train = desc["prepared_splits"]["train"]
        path = language / "prepared" / train["path"]
        corpus_id, revision = desc["corpus_id"], desc["revision"]
        train_hash = train["sha256"]
    elif corpus == "wikitext2" and m.get("protocol") == "SPEC-002-W2/P1":
        verified = json.loads((ROOT / "research/evidence/SPEC-002-W2.json").read_bytes())
        train_hash = verified["full_train_sha256"]
        revision = verified["source_revision"]
        if (manifest_sha != verified["source_manifest_sha256"] or m["dataset_revision"] != revision
                or m["partitions"]["train"]["whole_articles"] != 600
                or m["partitions"]["train"]["full_corpus"]["sha256"] != train_hash
                or m["tokenizer_sha256"] != verified["tokenizer_sha256"]):
            raise ValueError("Whole-article training manifest differs from the audited WikiText source")
        corpus_id = "Salesforce/wikitext:wikitext-2-raw-v1:whole-articles-W2"
        path = language / "wikitext2-full-train.jsonl"
    elif corpus in {"ptb", "imdb"} and m.get("protocol") == "PROTO-001-P1/A1 complete train/dev with IMDb G2 source groups":
        expected = ROOT / "research/evidence/PROTO-001-full-train-dev-G2.json"
        if manifest_sha != sha256(expected):
            raise ValueError("Full train/dev source differs from the frozen group manifest")
        desc = m["corpora"][corpus]
        train = desc["partitions"]["train"]
        revision = desc["source_revision"]
        corpus_id = {"ptb": "wojzaremba/lstm:data/word-level-ptb:P1-train-priority",
                     "imdb": "stanfordnlp/imdb:plain_text:movie-groups-G2"}[corpus]
        train_hash = train["sha256"]
        path = language / train["name"]
    else:
        raise ValueError("Unknown language corpus manifest and version")
    if sha256(path) != train_hash:
        raise ValueError("Training corpus bytes differ from the pinned manifest")
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    identity = {"model": a["model_id"], "revision": a["revision"], "acquisition_sha256": ACQUISITION_SHA,
                "manifest_sha256": manifest_sha, "tokenizer_sha256": a["files"]["tokenizer.json"]["sha256"],
                "train_sha256": train_hash, "corpus": corpus_id, "corpus_revision": revision,
                "input_split": "train", "transformers": version("transformers"), "tokenizers": version("tokenizers")}
    return path, tokenizer, identity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--language", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stop-step", type=int, help="Absolute inclusive logical optimizer-attempt count")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-inputs", action="store_true", help="Verify pinned sources and exit before training")
    args = parser.parse_args(argv)
    cfg = TrainConfig(**json.loads(args.config.read_text(encoding="utf-8-sig")))
    path, tokenizer, identity = verified_sources(args.model, args.language, cfg.corpus)
    if args.check_inputs:
        print(json.dumps({"sources": identity, "config": asdict(cfg)}, indent=2))
        return
    if args.output is None or args.stop_step is None:
        parser.error("Training requires --output and --stop-step")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.90)
    seed_run(cfg.seed)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    teacher = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True, use_safetensors=True,
                                              torch_dtype=dtype, attn_implementation="sdpa").to(device)
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    if teacher.config.vocab_size != vocab:
        raise ValueError("Tokenizer and model vocabulary sizes disagree")
    config = GPT2Config(vocab_size=vocab, n_positions=cfg.positions, n_layer=cfg.student_layers,
                        n_embd=cfg.student_width, n_head=cfg.student_heads, use_cache=False,
                        bos_token_id=teacher.config.bos_token_id, eos_token_id=teacher.config.eos_token_id,
                        resid_pdrop=cfg.dropout, embd_pdrop=cfg.dropout, attn_pdrop=cfg.dropout)
    config._attn_implementation = "sdpa"
    student = GPT2LMHeadModel(config).to(device)
    docs = TrainDocuments(path, lambda text: tokenizer.encode(text, add_special_tokens=False).ids)
    if docs.sha256 != identity["train_sha256"]:
        raise ValueError("Training bytes changed after verification")
    identity["runner_sha256"] = sha256(Path(__file__))
    identity["gpu"] = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    result = run_segment(teacher, student, docs, cfg, pad_id=teacher.config.eos_token_id,
                         source_identity=identity, output=args.output, stop_step=args.stop_step,
                         resume=args.resume, checkpoint_every=args.checkpoint_every)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
