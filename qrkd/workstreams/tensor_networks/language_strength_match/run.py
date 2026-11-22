"""Fit-only W2-GMATCH calibration, runnable outside a Git checkout.
Pass an unpacked native de70cf1 source tree and the existing public input root.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from calibration import (ANCHOR_HASHES, DROPOUT_SEED, OWNED, SEED, TAPE,
                         calibrate_loaded, digest, need, roster)


SOURCES = {
    "scripts/run_comparative_language.py": "bd92dd15286f8daa10e98b61cd5c55be43376da3ff232cb381d945ac45bc015a",
    "scripts/run_language_distillation.py": "c64496c11c819677c8caaec4c41ecd9d78e4aca8003f3382cd81e75383281358",
    "src/qrkd/comparative_language_train.py": "81f0cb1246181a27c1251de68b17c05659e607dc6b8b6f449e9135e6c52d538f",
    "src/qrkd/comparative_language.py": "2c99de7bd447d8d28357e5f769b5816dff2890c2a638780791f8cfad66cb91ab",
    "src/qrkd/features.py": "b7968a528473ad0cdf099995eb424eb3fd5d347ecce320edda6e7ae4b764fef8",
    "src/qrkd/comparative_relations.py": "908517ae692edc2aa1121ee6e1468a657219ef20c04b557e5c798224d1715c31",
    "src/qrkd/baselines.py": "2e176851df56d0f915371e22fb16cf4e537d2adf70913e694b949a169e8e5006",
    "src/qrkd/language_training.py": "5a8ce2e647eab6437dc65eee9b256b09c2d36f3976188eaa065e03b0521f7c51",
    "src/qrkd/training.py": "2d42ce4495ac5f86ea0034c10627217b3886cd02cacfb13b2505823cbabe4ee8",
    "src/qrkd/comparative_design.py": "55e1242316eea4e4b9d170517aa48ce2be898030bfe15aea52782c1668599004",
    "configs/experiments/base002_registration.json": "848c511cf41cc6a97d52072f83ae3c1046a2f190eda4f7f63997035d327cf759"
}
NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
TOKENIZER = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
CHECKPOINT = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
TRAIN = "07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_native(root):
    for rel, expected in SOURCES.items():
        source = (root / rel).read_bytes().replace(b"\r\n", b"\n")
        need(hashlib.sha256(source).hexdigest() == expected, f"Native bytes changed: {rel}")
    sys.path[:0] = [str(root / "scripts"), str(root / "src")]
    import run_comparative_language as base
    from qrkd import comparative_language_train as native
    for mod in (base, native):
        need(Path(mod.__file__).resolve().is_relative_to(root), "Native import from incorrect source tree")
    return base, native


def train_inputs(base, native, input_root, native_root):
    from tokenizers import Tokenizer
    model = input_root / "spec002-gpt2-checkpoint-20261122T050508Z" / "model"
    ledger = input_root / "proto001-wikitext-articles-v2"
    reg = json.loads((native_root / "configs/experiments/base002_registration.json").read_bytes())
    need(file_hash(model / "tokenizer.json") == TOKENIZER and file_hash(ledger / "wikitext2.train.jsonl") == TRAIN,
         "Tokenizer or fit release changed.")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    rows, _, manifest = base.load_lane(ledger, "train", tok, vocab=50257)
    schedule, plan = base.schedule_for(rows, reg, SEED)
    tape = schedule[:127]
    need(len(tape) == 127 and sum(w.owned for b in tape for w in b) == 32976, "LU1 dose changed")
    need(digest([roster(b) for b in tape]) == TAPE, "LU1 tape digest differs")
    need(tuple(digest(roster(b)) for b in tape[:4]) == ANCHOR_HASHES, "Anchor fingerprint changed")
    need(tuple(sum(w.owned for w in b) for b in tape[:4]) == OWNED and
         plan["seeds_epoch_zero"]["dropout"] == DROPOUT_SEED, "Fit token count or dropout stream changed")
    anchors = []
    for j, b in enumerate(tape[:4]):
        records = []
        for r, w in zip(roster(b), b):
            pos = native._eligible_positions(w)
            records.append({**r, "positions":pos, "owned":w.owned,
                            "ordered_pairs":[(i,k) for i,k in ((0,1),(1,2),(0,1),(2,3)) if k < len(pos)]})
        anchors.append({"anchor_index":j, "roster_sha256":ANCHOR_HASHES[j], "rows":records})
    inventory = {"native_commit":NATIVE, "verified_native_sources":SOURCES, "fit_sha256":TRAIN,
                 "tokenizer_sha256":TOKENIZER, "registered_checkpoint_sha256":CHECKPOINT,
                 "schedule_sha256":TAPE, "seed":SEED, "dropout_seed":DROPOUT_SEED, "owned":32976,
                 "fit_documents":len(rows), "fit_release_sha256":manifest["release_sha256"], "anchors":anchors,
                 "development_payloads_opened":0}
    return reg, model, ledger, tape, inventory


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", required=True, type=Path)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory; partial anchor receipts are retained.")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--verify-inputs-only", action="store_true", help="Retokenize fit articles; load no models.")
    parser.add_argument("--cpu-core", type=int, help="Logical CPU within the assigned affinity mask.")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if args.cpu_core is not None:
        import psutil
        process = psutil.Process()
        need(args.cpu_core in process.cpu_affinity(), "Requested CPU unavailable")
        process.cpu_affinity([args.cpu_core])
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        root = args.native_root.resolve()
        base, native = load_native(root)
        reg, model, ledger, tape, inventory = train_inputs(base, native, args.input_root.resolve(), root)
        inventory["verified_scripts_sha256"] = {f:file_hash(Path(__file__).with_name(f)) for f in ("calibration.py","run.py")}
        write(args.output/"inputs.json", inventory)
        if args.verify_inputs_only:
            write(args.output/"status.json", {"status":"input identities verified", "model_forwards":0, "optimizer_updates":0})
            return
        need(file_hash(model/"model.safetensors") == CHECKPOINT, "Real teacher archive changed")
        teacher, _, _, cfg, device = base.model_inputs(args, model, ledger, reg)
        student = base.initialized_student(reg["study_id"], SEED, cfg, device).train()
        trial = SimpleNamespace(family="trig_r1", scale=1, temperature=2, beta=.5, relation_coefficient=4)
        result = calibrate_loaded(base, native, teacher, student, tape, reg["native_training"]["language"],
                                  reg["losses"], trial, cfg.eos_token_id, DROPOUT_SEED,
                                  on_anchor=lambda row: write(args.output/f"anchor-{row['anchor_index']:02}.json", row))
        write(args.output/"calibration.json", result)
        write(args.output/"status.json", {"status":"four fitting anchors complete", "lambda_sparse":result["lambda_sparse"],
                                         "optimizer_updates":0, "development_scores":0})
        print(json.dumps({"lambda_sparse":result["lambda_sparse"], "joint_scaled_norm_ratio":result["joint_scaled_norm_ratio"]}))
    except BaseException as error:
        write(args.output/"failure.json", {"class":type(error).__name__, "message":str(error)})
        raise


if __name__ == "__main__":
    main()
