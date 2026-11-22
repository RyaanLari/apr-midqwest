"""Rebuild all synthetic losses, exact packed masks and observed NPY logits from pristine Git bytes."""
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

REF="413f3f3cf27baeea8d482f2631c04dec0f905867"
PREFIX="handoff/language-minilm-v1/peer/w2-teacher-ref/source/"


def load(path):return subprocess.check_output(["git","show",REF+":"+PREFIX+path])
def sha(b):return sha256(b).hexdigest()


def bits_for(values):
    return np.packbits(np.asarray(values,dtype=bool).ravel(),bitorder="little").tobytes().hex()


def calculate():
    result=json.loads(load("synthetic/result.json"));witnesses=json.loads(load("synthetic/witnesses.json"))["witnesses"]
    error=[];werror=[]; totals=[];owners=[];mask_checks=0;cells=0
    for i,art in enumerate(result["articles"]):
        name=f"synthetic:{i:02d}"
        seq=[(3*i+5*k+k//4)%17 for k in range(13+(7*i)%19)]
        bu=load("synthetic/"+art["file"]);assert sha(bu)==art["sha256"]
        row=json.loads(bu);assert row["article_id"]==name
        # Each row of the synthetic head is exactly a quadratic in output-token distance.
        losses={}
        for j in range(1,len(seq)):
            center=(seq[j-1]*7+3)%17
            values=[struct.unpack("<f",struct.pack("<f",-(v-center)**2/11))[0] for v in range(17)]
            logit=values[seq[j]]
            # Max is zero at center. Sum with a separate Python libm accumulator.
            z=math.log(math.fsum(math.exp(v) for v in values))
            losses[j]=z-logit;owners.append((name,j))
            for witness in (w for w in witnesses if (w["document_id"],w["target_offset"])==(name,j)):
                b=load("synthetic/"+witness["npy_file"]);x=np.load(BytesIO(b),allow_pickle=False)
                assert sha(b)==witness["npy_sha256"] and sha(x.tobytes())==witness["raw_sha256"]
                assert x.tolist()==values and witness["target_logit"]==logit and witness["target_token_id"]==seq[j]
                werror.append(max(abs(witness["nll"]-losses[j]),abs(witness["logsumexp"]-z)))
        totals.append(math.fsum(losses.values()))
        error.append(abs(totals[-1]-art["sum"]))
        assert len(losses)==art["owned"] and row["per_article"]["valid_tokens"]==len(losses)
        seen=[]
        for m in row["masks"]:
            spans=m["window_spans"]
            width=max(end-start for start,first,end in spans)
            a=[];o=[];tokens=[]
            for start,first,end in spans:
                a.append([start+p<end for p in range(width)])
                o.append([first<=start+p+1<end for p in range(width-1)])
                tokens.append(seq[start:end]+[16]*(width-(end-start)))
                seen.extend(range(first,end))
            assert m["attention_mask"]["packed_little_bit_order_hex"]==bits_for(a)
            assert m["shifted_target_owner_mask"]["packed_little_bit_order_hex"]==bits_for(o)
            assert sha(np.asarray(tokens,dtype="<i8").tobytes())==m["input_ids_sha256_le_i8"]
            mask_checks+=1;cells+=sum(map(sum,o))
        assert seen==list(range(1,len(seq)))
    assert len(werror)==3 and max(werror)<1e-10 and max(error)<1e-9
    assert len(owners)==len(set(owners))==cells==result["owned_targets"]==588
    expected=math.fsum(totals);sub=math.fsum(t for i,t in enumerate(totals) if i not in (7,21))
    assert abs(expected-result["nll_sum_fp64"])<1e-9 and abs(sub-result["sensitivity_26"]["nll_sum_fp64"])<1e-9
    return {"source":REF,"score_py_sha256":sha(load("score.py")),"peer_smoke_sha256":sha(load("smoke.py")),
            "owner_keys":len(owners),"sensitivity_owned":result["sensitivity_26"]["owned_targets"],
            "mask_microbatches":mask_checks,"actual_logits_arrays":len(werror),"witness_max_abs":max(werror),
            "article_sum_max_abs":max(error),"oracle_kind":"independent scalar and packed-mask reconstruction",
            "real_model_calls":0,"real_teacher_scores_seen":0}


if __name__=="__main__":
    r=calculate()
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open("xb") as f:f.write((json.dumps(r,indent=2)+"\n").encode())
    print(json.dumps(r))
