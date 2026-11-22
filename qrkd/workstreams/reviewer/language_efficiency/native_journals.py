"""Replay W2 optimizer journals against retokenized fit rows and the immutable remote archive."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import random
import subprocess
import unicodedata
import zipfile

from tokenizers import Tokenizer
from utility_reader import digest


ARCHIVE = "fcc2b6813c4474941a2841548f150e8861f69775:handoff/language-utility-v1/peer/native-analysis.zip"
PREVIOUS = "d2a5c13f1f852c4aaaa4e29c7716be982e1c562b:handoff/language-utility-v1/peer/"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
METHODS = {"ordinary_kd":0,"registered_trig_r1":.025,"candidate_trig_r1":4.}


def git(spec):
    return subprocess.check_output(["git","show",spec])


def source_tape(root):
    tok_file = root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"
    records = (root/"artifacts/proto001-wikitext-articles-v2/wikitext2.train.jsonl").read_bytes()
    assert sha256(records).hexdigest()=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    assert sha256(tok_file.read_bytes()).hexdigest()=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    tokenizer = Tokenizer.from_file(str(tok_file))
    docs = {r["document_id"]:r for r in map(json.loads,records.splitlines())}
    assert len(docs)==256 and all(r["split"]=="train" for r in docs.values())
    order = sorted(docs)
    random.Random(int(digest(["BASE-002-D1",209837,"batch-order",0])[:16],16)).shuffle(order)
    windows = []
    for k in order:
        plain = unicodedata.normalize("NFC",docs[k]["text"].replace("\r\n","\n").replace("\r","\n"))
        encoded = tokenizer.encode(plain,add_special_tokens=False).ids
        assert all(0<=i<50257 for i in encoded)
        last = min(128,len(encoded))
        first = 1
        while first < last and len(windows)<508:
            start=max(last-128,0)
            ids=encoded[start:last]
            m={"epoch":0,"document_id":k,"start":start,"end":last,"first_owned":first,
               "input_token_ids_sha256":digest(ids)}
            n=last-first
            lo,hi=first-start-1,len(ids)-2
            short=list(range(lo,hi+1))
            standard=[1,len(ids)//3,2*len(ids)//3,hi]
            if n<=3:
                active=short
            elif lo<=1 and len(set(standard))==4:
                active=standard
            else:
                active=[lo+j*(n-1)//3 for j in range(4)]
            keys=[{"sample_id":f"0/{k}/{start}-{last}","document_id":k,"offset":start+i,"token_id":ids[i]} for i in active]
            windows.append((m, n, keys))
            first,last=last,min(last+64,len(encoded))
        if len(windows)==508:
            break
    groups=[windows[k:k+4] for k in range(0,508,4)]
    assert len(groups)==127 and digest([[w[0] for w in g] for g in groups])==TAPE
    return [(sum(w[1] for w in g),g[0][2]) for g in groups]


def main(root):
    tape=source_tape(root)
    archive=git(ARCHIVE)
    assert sha256(archive).hexdigest()=="511b73f6ded9181ec9ea68aa9ad17a1bcd72c655d60e5d141381f152438522a5"
    index=json.loads(git(PREVIOUS+"evidence/raw-sha256.json"))
    score=json.loads(git(PREVIOUS+"evidence/latest-run-status.json"))
    steps={}
    originals={}
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert len(z.infolist())==len(set(z.namelist()))==90
        for n in z.namelist():
            data=z.read(n)
            assert {"bytes":len(data),"sha256":sha256(data).hexdigest()}==index[n]
        for arm,coefficient in METHODS.items():
            folder=f"W2-LU1-R1/{arm}/"
            states=[json.loads(b) for b in z.read(folder+"optimizer-steps.jsonl").splitlines()]
            applied=[json.loads(b) for b in git(PREVIOUS+f"evidence/{arm}-applied-updates.jsonl").splitlines()]
            stats=Counter()
            err=[]
            raw=[]
            weighted=[]
            masks=Counter()
            loss_components=[]
            for i,((valid,keys),row,short) in enumerate(zip(tape,states,applied,strict=True),1):
                v=row["values"]
                assert row["step"]==short["step"]==i and v["optimizer_applied"] is short["optimizer_applied"] is True
                assert v["valid_targets"]==short["owned_targets"]==valid and row["owned_so_far"]==short["owned_so_far"]
                assert row["charged_global_attempt"]==short["charged_global_attempt"] and row["wall_s"]==short["wall_s"]
                assert v["scale_after"]>=v["scale_before"]>0
                assert v["task_ce_sum"]>0 and v["kd_sum"]>=0
                rel=0.
                if coefficient:
                    rv=v["relation"]
                    pairs=[[a,b] for a,b in ((0,1),(1,2),(0,1),(2,3)) if b<len(keys)]
                    triples=[[a,b,c] for a,b,c in ((0,1,2),(1,2,3)) if c<len(keys)]
                    assert rv["keys"]==keys and rv["pairs"]==pairs and rv["triples"]==triples
                    assert list(rv["raw_losses"])==["relation"]
                    rel=rv["raw_losses"]["relation"]
                    # Squared-fidelity Huber(delta=1) on entries in [0,1].
                    assert 0<=rel<=.5
                    masks[len(keys)]+=1
                    stats["ordered_pairs"]+=len(pairs)
                    stats["unique_edges_within_step"]+=len(set(map(tuple,pairs)))
                    raw.append(rel)
                    weighted.append(coefficient*rel)
                else:
                    assert v["relation"] is None
                base=(.5*v["task_ce_sum"]+.5*v["kd_sum"])/valid
                err.append(abs(v["objective"]-base-coefficient*rel))
                loss_components.append([v["task_ce_sum"],v["kd_sum"],rel])
            assert max(err)<1e-6
            originals[arm]=loss_components[0]
            endpoint=next(a["endpoints"][0] for a in score["arms"] if a["arm"]==arm)
            for i,entry in enumerate(endpoint["articles"]):
                restored=json.loads(z.read(folder+f"dev-step-0127/article-{i:02}.json"))
                assert restored==entry
            steps[arm]={"updates":len(states),"owned_targets":sum(v[0] for v in tape),"objective_max_abs":max(err),
                        "relation_positive":sum(x>0 for x in raw),"sum_weighted_relation_inputs":sum(weighted),
                        "raw_relation_range":[min(raw),max(raw)] if raw else None,"anchor_counts":dict(masks),
                        "pair_counts":dict(stats),"original_articles":len(endpoint["articles"])}
    assert len({tuple(v[:2]) for v in originals.values()})==1
    assert originals["candidate_trig_r1"][2]==originals["registered_trig_r1"][2]
    return {"native_archive_ref":ARCHIVE,"archive_sha256":sha256(archive).hexdigest(),"verified_members":90,
            "vocabulary_size":50257,"vocabulary_check":"Retokenized each visited training document and matched each selected original window and relation token; native full-vocabulary CE/KD code uses all 50,257 logits per predictor.",
            "verified_fit_schedule":TAPE,"step0_equal_CE_and_KD_sums":originals["ordinary_kd"][:2],
            "first_R1_raw":originals["candidate_trig_r1"][2],"cases":steps}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_bytes((json.dumps(main(a.root),indent=2)+"\n").encode())
