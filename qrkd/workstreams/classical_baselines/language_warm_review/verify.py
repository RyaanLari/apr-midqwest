"""Independent preflight of W2 warm continuation offsets and rounded AdamW."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
from types import ModuleType
import unicodedata

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["TOKENIZERS_PARALLELISM"]="false"

ROOT=Path(__file__).resolve().parents[3]
SOURCE="4654458916f265b3b7cf1ca543ab8a6384438200"
PROTOCOL="048e3cb88515ea977c19916d9d541bbfb1715cef"
NATIVE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
SOURCE_DIR="workstreams/tensor_networks/language_warm_r1/"
CONTROL="6f03f4e"
CONTROL_PATH="handoff/language-pair-coverage-v1/peer/gmatch/CONTROL-IDENTITIES.json"
TAPE="faaca177601c7cb1b3f5e776aa66964ebb4a8e38"
TAPE_FILE="workstreams/experiments/language_longer_dose/option.json"
REGISTRATION="configs/experiments/base002_registration.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stable(x):
    return sha(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode())


def blob(ref,path):
    return subprocess.check_output(["git","show",f"{ref}:{path}"],cwd=ROOT)


def literal(ref,path):
    return json.loads(blob(ref,path))


def schedule(data_root):
    from tokenizers import Tokenizer
    prior=literal(TAPE,TAPE_FILE)
    old=prior["fit_tape"]
    c=literal(CONTROL,CONTROL_PATH)
    arm=next(a for a in c["controls"] if a["arm"]=="ordinary_kd")
    identity=arm["checkpoint_scalar_prefix"]
    assert arm["checkpoint"]==prior["historic_127"]["ordinary_kd"]["checkpoint"]
    assert arm["checkpoint"]=={"bytes":364172123,"sha256":"d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"}
    assert arm["native_student_tensor_sha256_from_terminal"]=="d96ffdae1e4da1803ec30c8a179c94cc31029419b05793408224056426b21e20"
    assert identity==dict(execution="fb889aae0f6254fdfcded77909b013009bca00ba83c53bf5aa3c523b0f7c5dff",
                          arm="ordinary_kd",initialization_sha256="d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc",
                          family="ordinary_kd",slot=3,seed=209837,temperature=2,beta=.5,
                          relation_coefficient=0,scale=1,step=127,owned=32976)
    assert arm["applied_updates"]==127 and arm["fit_tape_sha256"]==old["prefix_127_sha256"]
    config=literal(NATIVE,REGISTRATION)
    model=data_root/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"
    ledger=data_root/"proto001-wikitext-articles-v2"
    fit_file=ledger/"wikitext2.train.jsonl"
    assert sha(fit_file.read_bytes())==prior["fit_payload_sha256"]
    assert sha(model.read_bytes())==prior["tokenizer_sha256"]
    released=literal(NATIVE,REGISTRATION)["native_training"]["language"]
    assert (released["train_context"],released["train_stride"],released["logical_rows"],released["dropout"])==(128,64,4,0)
    tokenizer=Tokenizer.from_file(str(model))
    raw=[json.loads(line) for line in fit_file.read_bytes().splitlines() if line]
    docs={x["document_id"]:x for x in raw}
    assert len(docs)==len(raw)==len({r["source_group"] for r in raw})==256
    assert all(r["split"]=="train" for r in raw)
    order=sorted(docs)
    rng_seed=int(stable([config["study_id"],209837,"batch-order",0])[:16],16)
    assert rng_seed==prior["paired_streams"]["batch-order"]
    random.Random(rng_seed).shuffle(order)
    # Form disjoint owned target intervals first, then attach context to each interval's right edge.
    def rows():
        for key in order:
            text=unicodedata.normalize("NFC",docs[key]["text"].replace("\r\n","\n").replace("\r","\n"))
            ids=tokenizer.encode(text,add_special_tokens=False).ids
            cuts=[1,*range(128,len(ids),64),len(ids)]
            for lo,hi in itertools.pairwise(cuts):
                if hi<=lo:
                    continue
                start=max(0,hi-128)
                assert start<lo
                window=ids[start:hi]
                yield dict(epoch=0,document_id=key,start=start,end=hi,first_owned=lo,
                           input_token_ids_sha256=stable(window)),window
    stream=rows()
    batches=[list(itertools.islice(stream,4)) for _ in range(254)]
    assert all(len(batch)==4 for batch in batches)
    manifest=[[r for r,ids in batch] for batch in batches]
    assert stable(manifest)==old["full_254_sha256"]
    assert stable(manifest[:127])==old["prefix_127_sha256"]
    assert stable(manifest[127:])==old["new_128_through_254_sha256"]
    assert manifest[127]==old["first_charge"]["rows"] and stable(manifest[127])==old["first_charge"]["batch_sha256"]
    assert manifest[-1]==old["last_charge"]["rows"]
    previously={(x["document_id"],i) for b in manifest[:127] for x in b
                for i in range(x["first_owned"],x["end"])}
    whole={(x["document_id"],i) for b in manifest for x in b for i in range(x["first_owned"],x["end"])}
    assert len(previously)==32976 and len(whole)==65755
    assert sum(x["end"]-x["first_owned"] for b in manifest for x in b)==len(whole)
    upcoming=[]
    for i,b in enumerate(batches[127:131],127):
        w,ids=b[0]
        loc=[k for k in range(len(ids)-1) if w["start"]+k+1 in range(w["first_owned"],w["end"])]
        assert loc==list(range(63,127)) and len(ids)==128
        picked=[loc[k] for k in (0,21,42,63)]
        first={}
        for k in picked:
            first[w["start"]+k]=ids[k]
        owners={(x["document_id"],j) for x,_ in b for j in range(x["first_owned"],x["end"])}
        assert len(owners)==sum(x["end"]-x["first_owned"] for x,_ in b) and not owners&previously
        if i==127:
            assert len(owners)==old["first_charge"]["owned"]==256
        upcoming.append(dict(anchor_index=i,possible_step=i+1,same_warmed_step=127,
                             batch_sha256=stable(manifest[i]),rows=manifest[i],owned=len(owners),
                             first_B1_semantic_local_predictors=picked,first_B1_semantic_absolute_predictors=list(first),
                             first_B1_ordered_edge_occurrences=[[0,1],[1,2],[0,1],[2,3]]))
    return dict(custody_receipt=CONTROL,ordinary_archive=arm["checkpoint"],
                warm_tensor_sha256=arm["native_student_tensor_sha256_from_terminal"],
                checkpoint_bytes_read_locally=0,first_batch=manifest[127],owned_prefix=len(previously),
                owned_full=len(whole),tape_full=stable(manifest),subset_sha256=stable(manifest[127:131]),
                checked_anchors=upcoming)


def independent_math():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    src=blob(SOURCE,SOURCE_DIR+"math_probe.py")
    module=ModuleType("source_under_review")
    exec(compile(src,"math_probe.py","exec"),module.__dict__)
    settings=dict(lr=5e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    generator=torch.Generator(device="cpu").manual_seed(20261122)
    recorded=[]
    for magnitude in (1e-7,1e-4,1.,1e3):
        p=torch.randn(57,generator=generator)*magnitude
        b=torch.randn(57,generator=generator)*.04
        r=torch.randn(57,generator=generator)*.004
        m=torch.randn(57,generator=generator)*.02
        v=torch.randn(57,generator=generator).abs()*.01
        originals=[a.clone() for a in (p,b,r,m,v)]
        measured=[module.next_delta(p,g,m,v,127,settings) for g in (b,b+r)]
        expected=[]
        for g in (b,b+r):
            toy=torch.nn.Parameter(p.clone())
            opt=torch.optim.AdamW([toy],foreach=False,fused=False,**settings)
            opt.state[toy]={"step":torch.tensor(127.),"exp_avg":m.clone(),"exp_avg_sq":v.clone()}
            toy.grad=g.clone()
            opt.step()
            assert opt.state[toy]["step"]==128
            expected.append(toy.detach().double()-p.double())
        assert all(torch.equal(x,y) for x,y in zip(measured,expected,strict=True))
        assert all(torch.equal(x,y) for x,y in zip((p,b,r,m,v),originals,strict=True))
        first,alternate=measured
        recorded.append(dict(parameter_magnitude=magnitude,base_raw_gradient_norm=float(b.norm()),
                             relation_gradient_norm=float(r.norm()),max_cpu_adamw_error=0.,
                             overwritten_parameters_or_moments=False,
                             changed_rounded_coordinates=int((alternate!=first).sum()),
                             total_surrogate_coordinates=len(p),delta_norm=float(first.norm()),
                             delta_difference_norm=float((alternate-first).norm())))
    def fake(ratios,cs):
        return [{"full":{"relation_to_ordinary":r,"signed_cosine":c}} for r,c in zip(ratios,cs,strict=True)]
    fixtures=[(.01,[.1,.2,.4,0],True),(.10,[.1,.3,-.03,.2],True),
              (.10000001,[.1,.3,.4,.2],False),(.01,[.1,0,-.1,.2],False)]
    for ratio,cs,allowed in fixtures:
        d=module.gate(fake([ratio]*4,cs))
        assert (d["decision"]=="eligible_for_separate_paired_suffix_ticket")==allowed
    assert module.gate(fake([.02,.03,float("nan"),.01],[.1]*4))["decision"]=="unassessable"
    assert module.gate(fake([.02,.03,0,.01],[.1]*4))["decision"]=="unassessable"
    # Four values use the mean of the interior pair, not its lower member.
    assert math.isclose(module.gate(fake([.004,.009,.011,.2],[.1]*4))["median_ratio"],.010)
    assert not torch.cuda.is_initialized()
    return dict(reference="independent actual CPU torch.optim.AdamW on disposable FP32 tensors",
                torch=torch.__version__,fixture_count=len(recorded),cases=recorded,
                cuda_initialized=False,real_checkpoint_model_loads=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    r=dict(candidate=SOURCE,protocol=PROTOCOL,reviewer="01a20188-578d-7c50-9e0a-8b861cdf3f46",
           fit_roster=schedule(args.data_root),synthetic_adamw=independent_math(),
           artifact_sha256={f:sha(blob(SOURCE,SOURCE_DIR+f)) for f in ("probe.py","math_probe.py","supervise.py","smoke.py")})
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print("Warm-R1 exact 254 train-only tape and four disposable single-tensor AdamW checks passed.")


if __name__=="__main__":
    main()
