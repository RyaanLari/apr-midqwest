"""Accession stored bank cells and exercise failed access/pairing paths without fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd.feature_bank import TrajectoryBank, ids_digest, sha256, write_json
from qrkd.vision_models import build_vision_model


def expect_error(call, message):
    try:
        call()
    except ValueError as exc:
        assert message in str(exc), (message, str(exc))
        return str(exc)
    raise AssertionError(f"Bad access/corruption was accepted: {message}")


def verify_cells(path):
    m=json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    bank=TrajectoryBank(path,expected_manifest_sha256=sha256(path/"manifest.json"))
    for name, desc in m["files"].items():
        assert sha256(path/name)==desc["sha256"] and (path/name).stat().st_size==desc["bytes"]
    checks=[]
    for cohort, purpose, steps in (("fit","fit",bank.steps[:1]),("validation","validate",bank.steps[:2]),
                                   ("late","late_score",bank.steps)):
        key_ref=None
        for step in steps:
            cell=bank.load(cohort,step,purpose=purpose)
            assert not cell.student.flags.writeable and not cell.teacher.flags.writeable and cell.valid.all()
            keys=cell.keys
            if key_ref is None:
                key_ref=keys
            assert keys==key_ref
            pairs=cell.endpoint_pairs()
            assert np.array_equal(cell.pair_indices(pairs),cell.pairs)
            assert len(set(pairs))==len(pairs) and all(i<j for i,j in cell.pairs)
            if m["modality"]=="mnist":
                s,t=cell.vectors("flatten_chw_C")
                assert np.array_equal(s[0],cell.student[0].ravel(order="C")) and s.shape[1]==t.shape[1]==192
            else:
                s,t=cell.vectors("token_binmean32_v1")
                for x,y in ((cell.student,s),(cell.teacher,t)):
                    manual=np.array([segment.mean(dtype=np.float64) for segment in np.split(x[0],32)])
                    assert np.max(np.abs(y[0]-manual))<2e-5
            checks.append({"cohort":cohort,"step":step,"rows":len(keys),"pairs":len(pairs),
                           "key_hash":ids_digest(keys),"ordered_endpoint_pair_sha256":ids_digest(pairs)})
    f=bank.load("fit",0,purpose="fit")
    v=bank.load("validation",0,purpose="validate")
    failed={
        "future_fit":expect_error(lambda:bank.load("fit",bank.steps[1],purpose="fit"),"Checkpoint unavailable"),
        "validation_fit":expect_error(lambda:bank.load("validation",0,purpose="fit"),"Access purpose"),
        "late_fit":expect_error(lambda:bank.load("late",bank.steps[-1],purpose="fit"),"Access purpose"),
        "final_as_validation":expect_error(lambda:bank.load("validation",bank.steps[-1],purpose="validate"),"Checkpoint unavailable"),
        "cross_cohort_endpoint":expect_error(lambda:f.pair_indices([(f.keys[0],v.keys[0])]),"Endpoint does not belong"),
    }
    # Use a temporary copy so the retained bank remains byte-identical. First test byte pin,
    # then correctly rehash the corrupted file to exercise the distinct semantic guard.
    with tempfile.TemporaryDirectory() as tmp:
        scratch=Path(tmp)
        rec=m["cohorts"]["fit"]
        for name in (rec["teacher"],rec["students"]["0"],rec["rows"],rec["pairs"],"manifest.json"):
            shutil.copyfile(path/name,scratch/name)
        teacher=scratch/rec["teacher"]
        with np.load(teacher,allow_pickle=False) as z:
            k,x,b=z["keys"].copy(),z["values"].copy(),z["valid"].copy()
        k[[0,1]]=k[[1,0]]
        x[[0,1]]=x[[1,0]]
        np.savez_compressed(teacher,keys=k,values=x,valid=b)
        failed["altered_bytes"]=expect_error(lambda:TrajectoryBank(scratch).load("fit",0,purpose="fit"),"integrity")
        m["files"][teacher.name]={"bytes":teacher.stat().st_size,"sha256":sha256(teacher)}
        write_json(scratch/"manifest.json",m)
        failed["swapped_teacher_rows"]=expect_error(lambda:TrajectoryBank(scratch).load("fit",0,purpose="fit"),"semantic row")
    return bank, {"cells":checks,"rejected":failed,"verified_entries":len(m["files"])}


def vision_witness(bank, model_root, vision_root):
    cell=bank.load("fit",0,purpose="fit")
    ids=[r["idx"] for r in cell.rows[:3]]
    images=np.memmap(vision_root/"MNIST/raw/train-images-idx3-ubyte",mode="r",dtype="u1",offset=16,shape=(60000,28,28))
    labels=np.memmap(vision_root/"MNIST/raw/train-labels-idx1-ubyte",mode="r",dtype="u1",offset=8,shape=(60000,))
    assert [r["label"] for r in cell.rows[:3]]==list(labels[ids])
    compared={}
    for role,field in (("teacher","state"),("student","model")):
        info=bank.manifest["models"]["teacher" if role=="teacher" else "student_0"]
        model=build_vision_model("mnist",role).eval()
        model.load_state_dict(torch.load(model_root/info["checkpoint"],map_location="cpu",weights_only=True)[field])
        x=torch.tensor(images[ids],dtype=torch.float32).unsqueeze(1)/255.
        with torch.inference_mode():
            # Stage-by-stage direct traversal uses the actual model's layer modules.
            for op in model.trunk.children():
                x=op(x)
        err=float(np.max(np.abs(getattr(cell,role)[:3]-x.numpy())))
        assert err<2e-6
        compared[role]=err
    draws=json.loads((bank.root/"development_draws.json").read_text(encoding="utf-8"))
    val=bank.load("validation",0,purpose="validate")
    all_keys=[]
    for stated in draws:
        keys=sorted(val.keys)
        random.Random(stated["seed"]).shuffle(keys)
        assert keys[:24]==stated["ordered_keys"] and stated["class_equality_nonconstant"]
        all_keys+=keys[:24]
    assert len(all_keys)==len(set(all_keys))==72
    return {"three_direct_fit_rows_max_abs_error":compared,"disjoint_d1_positions":len(set(all_keys))}


def language_witness(bank,model_root):
    from transformers import GPT2Config,GPT2LMHeadModel
    from tokenizers import Tokenizer
    from qrkd.language_eval import canonical_text
    cell=bank.load("fit",0,purpose="fit")
    prefixes=json.loads((bank.root/"fit.prefixes.json").read_text(encoding="utf-8"))
    selected=prefixes[0]
    tokenizer=Tokenizer.from_file(str(model_root/"tokenizer.json"))
    # The source texts are checked separately at construction. Here we check the archived
    # prefix intact, its inverse vocabulary IDs and every offset mask for the whole bank.
    assert all(0<=i<tokenizer.get_vocab_size() for i in selected["prefix"])
    for cohort,purpose in (("fit","fit"),("validation","validate"),("late","late_score")):
        raw=json.loads((bank.root/f"{cohort}.prefixes.json").read_text(encoding="utf-8"))
        lookup={d["document_id"]:d for d in raw}
        for r in bank.load(cohort,0,purpose=purpose).rows:
            d=lookup[r["document_id"]]
            tokens=d["prefix"]
            i=r["offset"]
            assert r["token_id"]==tokens[i] and r["next_token_id"]==tokens[i+1]
            assert d["attention_mask"]==[True]*24 and r["window_start"]==0 and r["window_end"]==24
    compared={}
    for role in ("teacher","student"):
        if role=="teacher":
            model=GPT2LMHeadModel.from_pretrained(model_root,local_files_only=True,use_safetensors=True,
                                                  torch_dtype=torch.float32,attn_implementation="sdpa").eval()
        else:
            spec=bank.manifest["models"]["student_0"]["architecture"]
            cfg=GPT2Config(vocab_size=50257,n_layer=spec["n_layer"],n_embd=spec["n_embd"],n_head=spec["n_head"],
                           n_positions=spec["n_positions"],use_cache=False)
            cfg._attn_implementation="sdpa"
            model=GPT2LMHeadModel(cfg).eval()
            model.load_state_dict(torch.load(bank.root/"student_000.pt",map_location="cpu",weights_only=True))
        with torch.inference_mode():
            value=model.transformer(torch.tensor([selected["prefix"]]),use_cache=False).last_hidden_state
        positions=[r["offset"] for r in cell.rows if r["document_id"]==selected["document_id"]]
        err=float(np.max(np.abs(value[0,positions].numpy()-getattr(cell,role)[:len(positions)])))
        assert err<3e-4,(role,err)
        compared[role]=err
        del model
    return {"independent_single_prefix_batch_max_abs_error":compared,"stored_offsets_per_prefix":len(positions),
            "partition_token_and_next_token_ids_verified":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("mnist","wikitext","model","vision-root","trajectory","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result={}
    for name,path in (("mnist",args.mnist),("wikitext",args.wikitext)):
        bank,raw=verify_cells(path)
        witness=vision_witness(bank,args.trajectory,args.vision_root) if name=="mnist" else language_witness(bank,args.model)
        result[name]={"manifest_sha256":sha256(path/"manifest.json"),**raw,**witness}
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/"checks.json",result)
    print(json.dumps({k:{"cells":len(v["cells"]),"rejected":len(v["rejected"])} for k,v in result.items()}))


if __name__=="__main__":
    main()
