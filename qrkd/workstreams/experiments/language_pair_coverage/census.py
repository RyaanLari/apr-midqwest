"""Seal all 508 fit window identities without running a model or reading development."""

import argparse
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"language_utility"/"analysis"))
from freeze_witness import BASE,FIT,TAPE,TOKENIZER,relation_identity,sha
import run_cover

EXPECTED="e5f115bfaaaef3ff2c19e6e3b2677aeb27b4b9a9fa358859c10bec7987b3a36b"
NATIVE_FILES=("configs/experiments/base002_registration.json","src/qrkd/comparative_language.py",
              "src/qrkd/comparative_design.py","src/qrkd/language_training.py",
              "src/qrkd/comparative_language_train.py")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base-root","ledger","tokenizer","output"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    import subprocess
    base=args.base_root.resolve()
    native_git=lambda *a:subprocess.check_output(["git","-C",str(base),*a])
    if (native_git("rev-parse","HEAD").decode().strip()!=BASE or native_git("status","--porcelain")
        or sha(args.ledger/"wikitext2.train.jsonl")!=FIT or sha(args.tokenizer)!=TOKENIZER):
        raise ValueError("The fit-only source bytes differ.")
    for name in ("RAYON_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[name]="1"
    sys.path[:0]=[str(base/"src"),str(HERE.parent/"language_utility")]
    import torch
    from tokenizers import Tokenizer
    from qrkd.comparative_design import digest
    from qrkd.comparative_language import load_lane
    from run import training_tape
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    fit,_,_=load_lane(args.ledger,"train",tokenizer,vocab=50257)
    cfg=json.loads((base/NATIVE_FILES[0]).read_bytes())
    batches,tape,_=training_tape(fit,cfg,127)
    sequence=[]
    row_ledger=[]
    owned=0
    pairs=0
    for i,(batch,manifest) in enumerate(zip(batches,tape,strict=True),1):
        ordered=[]
        for slot,(window,identity) in enumerate(zip(batch,manifest,strict=True)):
            relation=relation_identity(window)
            key=digest(relation)
            ordered.append(key)
            n=len(relation["pairs"])
            owned+=window.owned
            pairs+=n
            row_ledger.append({"logical_update":i,"physical_slot_zero_based":slot,
                 **identity,"owned_targets":window.owned,"pair_occurrences":n,"relation_sha256":key,
                 "absolute_predictor_offsets":[anchor["offset"] for anchor in relation["keys"]],
                 "pair_indices":relation["pairs"]})
        sequence.append(ordered)
    if ((len(batches),len(row_ledger),owned,pairs,digest(sequence),digest(tape)) != (127,508,32976,2030,EXPECTED,TAPE)
        or torch.cuda.is_initialized()):
        raise ValueError("The exact ordered coverage/tape digest or CPU-only scope differs.")
    args.output.mkdir(parents=True,exist_ok=False)
    rows=args.output/"windows.jsonl"
    with rows.open("x",encoding="utf8",newline="\n") as f:
        for row in row_ledger:
            f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
    receipt={"native_source_commit":BASE,"input_release":"cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef",
             "native_source_file_sha256":{name:sha(base/name) for name in NATIVE_FILES},
             "coverage_driver_sha256":sha(HERE/"run_cover.py"),"census_source_sha256":sha(Path(__file__)),
             "independent_relation_generator_sha256":sha(HERE.parent/"language_utility"/"analysis"/"freeze_witness.py"),
             "fit_payload_sha256":FIT,"tokenizer_sha256":TOKENIZER,"frozen_tape_sha256":TAPE,
             "registered_all_row_relation_sha256":EXPECTED,"window_ledger_sha256":sha(rows),
             "seed":209837,"logical_batches":127,"physical_rows":508,"owned_training_targets":owned,
             "ordered_pair_occurrences":pairs,"model_forwards":0,"optimizer_updates":0,
             "cuda_initialized":False,"development_loaded":False,"argv":[sys.executable,*sys.argv]}
    out=args.output/"census.json"
    out.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8",newline="\n")
    index={file.name:{"bytes":file.stat().st_size,"sha256":sha(file)} for file in (out,rows)}
    manifest=args.output/"files.json"
    manifest.write_text(json.dumps(index,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({"files_index_sha256":sha(manifest),"files":index}))


if __name__=="__main__":
    main()
