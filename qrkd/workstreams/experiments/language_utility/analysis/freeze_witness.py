"""Reconstruct the receipt-audit witness from the frozen public fit release."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
FIT = "07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
TOKENIZER = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relation_identity(row):
    lo, hi = row.first_target - row.start - 1, len(row.ids) - 2
    size = hi - lo + 1
    proposed = (1, len(row.ids)//3, 2*len(row.ids)//3, hi)
    if size < 4:
        anchors = range(lo, hi+1)
    elif proposed[0] >= lo and len(set(proposed)) == 4:
        anchors = proposed
    else:
        anchors = [lo + j*(size-1)//3 for j in range(4)]
    return {
        "keys": [{"sample_id":f"{row.epoch}/{row.document_id}/{row.start}-{row.end}",
                  "document_id":row.document_id,"offset":row.start+i,"token_id":row.ids[i]} for i in anchors],
        "pairs": [p for p in ((0,1),(1,2),(0,1),(2,3)) if p[1] < size],
        "triples": [p for p in ((0,1,2),(1,2,3)) if p[2] < size],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.base_root.resolve()
    if (subprocess.check_output(["git","rev-parse","HEAD"],cwd=base,text=True).strip()!=BASE
        or subprocess.check_output(["git","status","--porcelain"],cwd=base)
        or sha(args.ledger/"wikitext2.train.jsonl")!=FIT or sha(args.tokenizer)!=TOKENIZER):
        raise ValueError("Witness source/input differs from the frozen plan.")
    for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
        os.environ[var] = "1"
    sys.path.insert(0, str(base/"src"))
    sys.path.insert(1,str(Path(__file__).resolve().parent.parent))
    from tokenizers import Tokenizer
    from qrkd.comparative_design import digest
    from qrkd.comparative_language import load_lane
    import torch
    from run import training_tape
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    fit, _, _ = load_lane(args.ledger,"train",tokenizer,vocab=50257)
    registration = json.loads((base/"configs/experiments/base002_registration.json").read_bytes())
    batches, tape, _ = training_tape(fit, registration, 127)
    counts = [sum(w.owned for w in batch) for batch in batches]
    if digest(tape)!=TAPE or sum(counts)!=32976 or torch.cuda.is_initialized():
        raise ValueError("The real tokenizer tape or CPU-only scope differs.")
    per_step = []
    for i,(batch,owned) in enumerate(zip(batches, counts, strict=True),1):
        identity = relation_identity(batch[0])
        per_step.append({"step":i,"owned_targets":owned,"batch_sha256":digest(tape[i-1]),
                         "relation_sha256":digest(identity),"pair_occurrences":len(identity["pairs"])})
    output = {"native_commit":BASE,"fit_payload_sha256":FIT,"tokenizer_sha256":TOKENIZER,
              "native_tape_sha256":TAPE,"approved_seed":209837,"total_owned_fit_targets":sum(counts),
              "ordered_batch_digest_list_sha256":digest([r["batch_sha256"] for r in per_step]),
              "ordered_relation_digest_list_sha256":digest([r["relation_sha256"] for r in per_step]),
              "steps":per_step}
    with args.output.open("x",encoding="utf8",newline="\n") as handle:
        handle.write(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"witness_file":str(args.output),"sha256":sha(args.output),
                      "pair_digest":output["ordered_relation_digest_list_sha256"]}))


if __name__ == "__main__":
    main()
