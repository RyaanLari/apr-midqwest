"""Authenticate row-L2 actor receipts using raw train article bytes, without running models."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
import psutil
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/"language_efficiency_cost"))
from account import digest, plan, relation

TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
STUDENT="d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
TEACHER="60cf43970898870a23f76aaf30123b578c8deb012f8ba74cab5848eabdb080f2"
NATIVE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
OLD="a40d201"
BASE_GATE=(.01,.10)
FIELD_PATH="handoff/language-minilm-v1/peer/w2-l2-r1-pre/calibration.json"


def blob(ref,path):
    data=subprocess.check_output(["git","show",ref+":"+path],cwd=ROOT)
    return json.loads(data),sha256(data).hexdigest()


def checked(path,expected):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==expected
    return raw


def identities(root):
    a=root/"artifacts"
    words=checked(a/"proto001-wikitext-articles-v2/wikitext2.train.jsonl",
                  "07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91")
    vocab=checked(a/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json",
                  "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6")
    tokenizer=Tokenizer.from_str(vocab.decode())
    docs={}
    for line in words.splitlines():
        r=json.loads(line)
        doc=r["document_id"]
        assert r["split"]=="train" and doc not in docs
        text=unicodedata.normalize("NFC",r["text"].replace("\r\n","\n").replace("\r","\n"))
        docs[doc]=tokenizer.encode(text,add_special_tokens=False).ids
    assert len(docs)==256 and tokenizer.get_vocab_size()==50257
    reg,_=blob(NATIVE,"configs/experiments/base002_registration.json")
    tape=plan(docs,reg,209837)
    assert len(tape)==127 and digest(tape)==TAPE
    assert sum(w["end"]-w["first_owned"] for b in tape for w in b)==32976
    old,old_sha=blob(OLD,"handoff/language-pair-coverage-v1/peer/gmatch/calibration.json")
    anchors=[]
    for idx,b in enumerate(tape[:4]):
        assert b==old["anchors"][idx]["ordered_windows"]
        windows=[]
        for w in b:
            start,end,first,doc=(w[k] for k in ("start","end","first_owned","document_id"))
            ids=docs[doc][start:end]
            mask=[first<=j+1<end for j in range(start,end-1)]
            assert sum(mask)==end-first and digest(ids)==w["input_token_ids_sha256"]
            h=digest({"ids":[ids],"attention":[[True]*len(ids)],"owned_mask":[mask]})
            windows.append(dict(window=w,owned=end-first,mask_sha256=h))
        keys=relation(b,docs)
        keys["triples"]=[[0,1,2],[1,2,3]]  # Native metadata only. The fitted objective uses the pairs.
        assert len(keys["keys"])==4 and keys["pairs"]==[[0,1],[1,2],[0,1],[2,3]]
        anchors.append(dict(roster_sha256=digest(b),owned_targets=sum(r["owned"] for r in windows),
                            relation=keys,windows=windows))
    assert [r["owned_targets"] for r in anchors]==[319,256,256,256]
    return anchors,old_sha


def verify(record,anchors):
    assert record["seed"]==209837 and record["fit_tape_sha256"]==TAPE
    assert record["initialization_sha256"]==STUDENT and record["teacher_tensor_sha256"]==TEACHER
    assert record["device"]=="cpu" and record["parameter_dtype"]=="float32"
    assert record["teacher_dtype"]=="torch.float32" and record["isolated_numerical_scale"]==1.
    assert record["model_updates"]==0 and record["development_scores"]==0
    assert len(record["anchors"])==4
    ratios=[]; output=[]
    for i,(receipt,a) in enumerate(zip(record["anchors"],anchors)):
        assert receipt["anchor_index"]==i and receipt["identity_verified"] and receipt["scalars_finite"]
        assert all(receipt[k]==a[k] for k in ("roster_sha256","owned_targets"))
        assert len(receipt["windows"])==4
        for j,(w,ref) in enumerate(zip(receipt["windows"],a["windows"])):
            assert all(w[k]==v for k,v in ref.items()),(i,j)
            assert w["teacher_hidden_dtype"]==w["student_hidden_dtype"]=="torch.float32"
            if j==0:
                assert w["relation"]["shared_plan"]==a["relation"]
                assert all(0<=w["relation"][k]<=.5 for k in ("native_raw_huber","row_l2_raw_huber"))
            else:
                assert "relation" not in w
        norms=np.array([receipt[k] for k in ("ordinary_l2","native_weighted_l2","row_l2_weighted_l2")])
        assert np.all(np.isfinite(norms)) and (norms>0).all()
        gram=np.diag(norms**2)
        corr=np.eye(3)
        for k,(x,y) in (("ordinary_native",(0,1)),("ordinary_row_l2",(0,2)),("native_row_l2",(1,2))):
            dot=receipt["dot_"+k]
            cos=dot/(norms[x]*norms[y])
            assert math.isclose(cos,receipt["cosine_"+k],rel_tol=5e-13,abs_tol=1e-14)
            gram[x,y]=gram[y,x]=dot
            corr[x,y]=corr[y,x]=cos
        eig=np.linalg.eigvalsh(corr)
        assert eig.min()>-1e-11
        ratio=float(norms[2]/norms[0])
        assert ratio==receipt["row_l2_to_ordinary"] and norms[1]/norms[0]==receipt["native_to_ordinary"]
        assert all(0<=n<76 for n in receipt["none_gradient_tensors"].values())
        assert receipt["ce_sum"]>0 and receipt["temperature_scaled_kl_sum"]>=0
        base=(receipt["ce_sum"]*.5+receipt["temperature_scaled_kl_sum"]*.5)/a["owned_targets"]
        assert math.isclose(base,receipt["ordinary_loss"],rel_tol=1e-13)
        ratios.append(ratio)
        output.append(dict(index=i,roster_sha256=a["roster_sha256"],owned_targets=a["owned_targets"],
                           ordinary_l2=norms[0],native_weighted_l2=norms[1],row_l2_weighted_l2=norms[2],
                           ratio=ratio,cos_base_native=corr[0,1],cos_base_row_l2=corr[0,2],
                           cos_native_row_l2=corr[1,2],min_correlation_eigenvalue=eig.min(),
                           none_gradient_tensors=receipt["none_gradient_tensors"]))
    med=statistics.median(ratios)
    inside=BASE_GATE[0]<=med<=BASE_GATE[1]
    g=record["decision"]
    assert (g["lower"],g["upper"])==BASE_GATE and g["fixed_coefficient"]==.025
    assert g["four_row_l2_to_base_ratios"]==ratios and g["median_row_l2_to_base"]==med
    assert g["inside_registered_band"]==inside
    width=384
    n=(50257+1024)*width+6*(12*width**2+13*width)+2*width
    assert n==30339456 and 2+6*12+2==76
    return dict(anchors=output,median=med,within_registered_band=inside,coefficient=.025,
                unique_student_parameters=n,parameter_tensors=76,shared_forward_count_each_role=16,
                total_owned=1087,relation_occurrences=16,model_updates=0,development_scores=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical",type=Path,required=True)
    parser.add_argument("--field-commit")
    parser.add_argument("--field-path",default=FIELD_PATH)
    args=parser.parse_args()
    psutil.Process().cpu_affinity([1])
    anchors,old_sha=identities(args.canonical)
    out=dict(identity_only=not bool(args.field_commit),tape_sha256=TAPE,
             old_shared_roster_ref=OLD,old_shared_roster_sha256=old_sha,
             anchor_sha256=[a["roster_sha256"] for a in anchors],
             independent_16_B1_mask_sha256=[w["mask_sha256"] for a in anchors for w in a["windows"]])
    if args.field_commit:
        record,sha=blob(args.field_commit,args.field_path)
        out.update(field_commit=args.field_commit,field_path=args.field_path,field_sha256=sha,
                   checked=verify(record,anchors))
    print(json.dumps(out,indent=2,sort_keys=True,allow_nan=False))
