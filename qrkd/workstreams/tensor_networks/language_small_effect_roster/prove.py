"""Rebuild the fixed native fitting schedule and check pilot-only untrained initialization on one CPU."""
import argparse
from collections import Counter
from dataclasses import asdict
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

for flag in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[flag]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0",USE_FLAX="0")
from roster import HERE, NATIVE_STUDY, SEED_TAPE, TAPE, compact, dump_new, load_roster, stream

NATIVE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
OLD_STEPS="837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
OLD_PATH="workstreams/experiments/language_utility/analysis/training-witness.json"
SOURCE_ROOT="be1250509b02b79f1d21a034894c0be0c0071747"
ROSTER_SHA="a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"


def h(data):return sha256(data).hexdigest()


def native(root):
    sys.path.insert(0,str(HERE.parent/"language_strength_match"))
    import run as prior
    base,impl=prior.load_native(root)
    from qrkd.comparative_design import seed_for
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    return base,impl,prior,seed_for,torch


def tape(root,artifact_root,base,impl,prior,reg):
    import torch
    from tokenizers import Tokenizer
    fit=artifact_root/"proto001-wikitext-articles-v2"
    token=artifact_root/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"
    assert prior.file_hash(fit/"wikitext2.train.jsonl")==prior.TRAIN and prior.file_hash(token)==prior.TOKENIZER
    tokens,_,_=base.load_lane(fit,"train",Tokenizer.from_file(str(token)),vocab=50257)
    # The native scheduler ordinarily receives the trial seed. Every pair fixes this data seed, and the model seed stays in a different call.
    batches,record=base.schedule_for(tokens,reg,SEED_TAPE)
    raw=record["scheduled_windows"][:127];batches=batches[:127]
    hist=subprocess.check_output(["git","show",SOURCE_ROOT+":"+OLD_PATH]);assert h(hist)==OLD_STEPS
    reference=json.loads(hist); observed=[];per_doc=Counter();owners=set();pairs=Counter()
    for step,(batch,roster,historical) in enumerate(zip(batches,raw,reference["steps"],strict=True),1):
        first=batch[0]
        expected=[{"epoch":w.epoch,"document_id":w.document_id,"start":w.start,"end":w.end,"first_owned":w.first_target,
                   "input_token_ids_sha256":base.digest(w.ids)} for w in batch]
        assert roster==expected and len(batch)==4
        for w in batch:
            assert tuple(tokens[w.document_id][w.start:w.end])==tuple(w.ids)
            for j in range(w.first_target,w.end):
                k=(w.epoch,w.document_id,j);assert k not in owners; owners.add(k)
            per_doc[w.document_id]+=w.owned
        pos=impl._eligible_positions(first)
        shape=(1,len(first.ids),32)
        # Native _banks extracts and labels target tokens independently of the synthetic zero-valued feature holder.
        _,_,key=impl._banks(torch.zeros(shape),torch.zeros(shape),first)
        ij=[(i,j) for i,j in ((0,1),(1,2),(0,1),(2,3)) if j<len(key)]
        triple=[(i,j,k) for i,j,k in ((0,1,2),(1,2,3)) if k<len(key)]
        sem={"keys":[asdict(k) for k in key],"pairs":ij,"triples":triple}
        row={"step":step,"owned_targets":sum(w.owned for w in batch),"batch_sha256":base.digest(roster),
             "relation_sha256":base.digest(sem),"pair_occurrences":len(ij)}
        assert row==historical and all(first.first_target<=first.start+k+1<first.end for k in pos)
        pairs[len(ij)]+=1
        observed.append({**row,"windows":roster,"predictor_local_offsets":list(pos),"ordered_local_pairs":ij})
    assert len(owners)==sum(per_doc.values())==32976 and base.digest(raw)==TAPE
    return {"native_source":NATIVE,"data_seed_only":SEED_TAPE,"fixed_tape_sha256":TAPE,"public_fit_sha256":prior.TRAIN,
            "tokenizer_sha256":prior.TOKENIZER,"old_training_witness_sha256":OLD_STEPS,"logical_B4":len(observed),"physical_B1":4*len(observed),
            "owned":len(owners),"source_articles_in_prefix":dict(sorted(per_doc.items())),"pair_count_histogram":dict(sorted(pairs.items())),
            "all_student_arms_share_this_list":True,"rows":observed,"model_forwards":0,"optimizer_steps":0,"development_or_protected_rows_opened":0}


def actor_check(root,artifact_root,base,reg,seed_for,torch,roster):
    from tokenizers import Tokenizer
    from transformers import __version__ as transformers_version
    # Run the original native config constructor while replacing just teacher file materialization with read-only public config metadata.
    model_dir=artifact_root/"spec002-gpt2-checkpoint-20261122T050508Z/model"
    config_file=model_dir/"config.json";tokfile=model_dir/"tokenizer.json"
    assert h(config_file.read_bytes())=="0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"
    real_config=json.loads(config_file.read_bytes())
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.config=SimpleNamespace(**real_config)
    dummy=Stub()
    with patch.object(base,"verified_sources",return_value=(None,Tokenizer.from_file(str(tokfile)),{})),patch.object(base.GPT2LMHeadModel,"from_pretrained",return_value=dummy):
        _,_,_,cfg,dev=base.model_inputs(SimpleNamespace(device="cpu"),model_dir,None,reg)
    assert (cfg.vocab_size,cfg.n_positions,cfg.n_layer,cfg.n_embd,cfg.n_head,cfg.attn_pdrop,cfg.resid_pdrop,cfg.embd_pdrop)==(50257,1024,6,384,6,0,0,0)
    allrows=roster["pilot"]+roster["confirmation"]
    assert all(seed_for(NATIVE_STUDY,r["master_seed"],k)==r[f"{k}_seed"] for r in allrows for k in ("initialization","dropout"))
    # Check real initial states for eight pilot actors only. No confirmation actor or model forward is created.
    rows=[];seen=set()
    for r in roster["pilot"]:
        cpu_initial=torch.get_rng_state().clone()
        student=base.initialized_student(NATIVE_STUDY,r["master_seed"],cfg,dev)
        assert torch.equal(torch.get_rng_state(),cpu_initial),"native fork failed to preserve CPU caller RNG"
        model_sha=base.model_digest(student)
        assert model_sha not in seen;seen.add(model_sha)
        assert len(tuple(student.parameters()))==76 and sum(p.numel() for p in student.parameters())==30339456
        assert student.lm_head.weight is student.transformer.wte.weight and all(p.grad is None for p in student.parameters())
        torch.manual_seed(r["dropout_seed"]);stochastic=h(torch.get_rng_state().numpy().tobytes())
        rows.append({"index":r["index"],"master_seed":r["master_seed"],"native_student_tensor_sha256":model_sha,
                     "native_cpu_rng_sha256_after_paired_dropout_seed":stochastic})
        del student;gc.collect()
    # Repeat the first physical pilot's construction after perturbing unrelated RNG to prove independence. No second actor is kept simultaneously.
    test=roster["pilot"][0];torch.manual_seed(13);before=torch.get_rng_state().clone()
    actor=base.initialized_student(NATIVE_STUDY,test["master_seed"],cfg,dev)
    assert base.model_digest(actor)==rows[0]["native_student_tensor_sha256"] and torch.equal(before,torch.get_rng_state())
    torch.manual_seed(test["dropout_seed"]);assert h(torch.get_rng_state().numpy().tobytes())==rows[0]["native_cpu_rng_sha256_after_paired_dropout_seed"]
    assert len({r["native_cpu_rng_sha256_after_paired_dropout_seed"] for r in rows})==8
    return {"scope":"eight pilot initial tensor states only, plus index1 direct reconstruction; no confirmation actors","native_source":NATIVE,
        "torch":torch.__version__,"transformers":transformers_version,"device":"cpu","actual_initialization_constructions":9,"unique_student_parameters":30339456,
        "unique_parameter_tensors":76,"teacher_model_loaded":False,"full_student_actor_forwards":0,"optimizer_constructions":0,"optimizer_updates":0,
        "original_cpu_generator_restored_by_native_ctor":True,"cuda_initialized":torch.cuda.is_initialized(),"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("task",choices=("tape","initialization"))
    p.add_argument("--native-root",type=Path,required=True);p.add_argument("--artifact-root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    import psutil
    psutil.Process().cpu_affinity([6]);root=a.native_root.resolve();base,impl,prior,f,torch=native(root)
    reg=json.loads((root/"configs/experiments/base002_registration.json").read_bytes())
    assert reg["study_id"]==NATIVE_STUDY and h((HERE/"roster.json").read_bytes())==ROSTER_SHA
    r=tape(root,a.artifact_root,base,impl,prior,reg) if a.task=="tape" else actor_check(root,a.artifact_root,base,reg,f,torch,load_roster(HERE/"roster.json"))
    assert not torch.cuda.is_initialized();dump_new(a.output,r);print(json.dumps({k:v for k,v in r.items() if k!="rows"}))
