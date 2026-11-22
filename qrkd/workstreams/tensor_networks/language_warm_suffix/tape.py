"""Rebuild the entire score-free LU1 127+127 training tape and its sparse first-B1 support."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"language_warm_r1"))
from probe import FIT,FIRST,PREFIX,SUFFIX,TAPE,TOKENIZER,digest,native_sources,need,write


def explicit_support(w):
    low=w.first_target-w.start-1
    high=len(w.ids)-2
    n=high-low+1
    formula=(1,len(w.ids)//3,(2*len(w.ids))//3,high)
    if n<4:
        return tuple(range(low,high+1))
    if formula[0]>=low and len(set(formula))==4:
        return formula
    return tuple(low+k*(n-1)//3 for k in range(4))


def main():
    import os
    for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","RAYON_NUM_THREADS"):
        os.environ[key]="1"
    import psutil
    import torch
    from tokenizers import Tokenizer
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--native-root",type=Path,required=True);args.add_argument("--input-root",type=Path,required=True)
    args.add_argument("--output",type=Path,required=True);args.add_argument("--cpu",type=int,default=6)
    a=args.parse_args();psutil.Process().cpu_affinity([a.cpu])
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    root=a.native_root.resolve()
    base,native=native_sources(root)
    fit=a.input_root/"proto001-wikitext-articles-v2"
    tokfile=a.input_root/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"
    need(digest(fit/"wikitext2.train.jsonl")==FIT and digest(tokfile)==TOKENIZER,"Wrong fit corpus")
    data,_,_=base.load_lane(fit,"train",Tokenizer.from_file(str(tokfile)),vocab=50257)
    reg=json.loads((root/"configs/experiments/base002_registration.json").read_bytes())
    plan=deepcopy(reg)
    plan["native_training"]["language"]["owned_train_token_floor"]=65755
    batches,manifest=base.schedule_for(data,plan,209837)
    raw=manifest["scheduled_windows"]
    need(len(raw)==len(batches)==254 and (base.digest(raw),base.digest(raw[:127]),base.digest(raw[127:]),base.digest(raw[127]))==
         (TAPE,PREFIX,SUFFIX,FIRST),"Wrong parent tape")
    entries=[];owners=set();suffix_owners=[];pair_keys=[];presentations=[];cumulative=0
    for idx,(b,record) in enumerate(zip(batches,raw)):
        windows=[]
        for w,r in zip(b,record,strict=True):
            need(list(w.ids)==list(data[w.document_id][w.start:w.end]) and r=={"epoch":w.epoch,"document_id":w.document_id,
                 "start":w.start,"end":w.end,"first_owned":w.first_target,"input_token_ids_sha256":base.digest(w.ids)},
                 "Physical window or token identifiers changed")
            ids,att,mask=native.collate([w],0,torch.device("cpu"))
            expected=[w.first_target<=k<w.end for k in range(w.start+1,w.end)]
            need(ids.tolist()==[list(w.ids)] and att.all() and mask.tolist()==[expected] and sum(expected)==w.owned,
                 "Shifted causal owner mismatch")
            for k in range(w.first_target,w.end):
                key=(w.epoch,w.document_id,k)
                need(key not in owners,"Duplicated physical fitting target in prefix plus suffix")
                owners.add(key)
                if idx>=127:suffix_owners.append(key)
            windows.append({**r,"owned":w.owned})
        batch_owned=sum(w.owned for w in b);cumulative+=batch_owned
        if idx<127:
            if idx==126:need(cumulative==32976,"Prefix token count changed")
            continue
        w=b[0];pos=explicit_support(w)
        need(tuple(native._eligible_positions(w))==pos and all(w.first_target<=w.start+k+1<w.end for k in pos),
             "First semantic row disagrees with native causal/P1 correspondence")
        keys=[(w.epoch,w.document_id,w.start+p,int(w.ids[p])) for p in pos]
        e=[(u,v) for u,v in ((0,1),(1,2),(0,1),(2,3)) if v<len(pos)]
        semantic={"keys":[{"sample_id":f"{w.epoch}/{w.document_id}/{w.start}-{w.end}",
                           "document_id":k[1],"offset":k[2],"token_id":k[3]} for k in keys],
                  "pairs":e,"triples":[a for a in ((0,1,2),(1,2,3)) if a[-1]<len(keys)]}
        pair_keys.extend((idx,keys[u],keys[v]) for u,v in e)
        presentations.extend((idx,keys[j]) for edge in e for j in edge)
        entries.append({"tape_index":idx,"step":idx+1,"batch_sha256":base.digest(record),"owned_targets":batch_owned,
                        "total_owned_after":cumulative,"four_B1_rows":windows,"first_B1_predictor_offsets":list(pos),
                        "first_B1_absolute_predictors":[w.start+k for k in pos],"first_B1_relation_keys_sha256":base.digest(keys),
                        "relation_sha256":base.digest(semantic),"ordered_valid_pair_indices":e,"pair_occurrences":len(e)})
    need(cumulative==len(owners)==65755 and len(suffix_owners)==32779 and len(entries)==127,"Warm suffix target accounting")
    multiplicities=Counter(r["pair_occurrences"] for r in entries)
    panel={"native_source":"de70cf1dd6c0f57ef59455a8eefe5c493c5d722e","seed":209837,"fit_payload_sha256":FIT,
           "tokenizer_sha256":TOKENIZER,"prefix_sha256":PREFIX,"suffix_sha256":SUFFIX,"all_254_sha256":TAPE,
           "prefix_steps":127,"suffix_steps":len(entries),"B1_rows":4*len(entries),
           "prefix_owned":32976,"suffix_owned":32779,"whole_owned":cumulative,"distinct_source_articles":len({w.document_id for b in batches[127:] for w in b}),
           "suffix_owner_keys_sha256":base.digest(suffix_owners),"positive_tap_rows":sum(r["pair_occurrences"]>0 for r in entries),
           "ordered_pair_occurrences":len(pair_keys),"unique_pairs_within_anchor":len(set(pair_keys)),
           "predictor_endpoint_occurrences":len(presentations),"unique_predictor_owners_within_anchor":len(set(presentations)),
           "absolute_predictor_owner_doc_offsets":len({k[1][:3] for k in presentations}),
           "ordered_pair_key_stream_sha256":base.digest(pair_keys),"ordered_predictor_stream_sha256":base.digest(presentations),
           "edge_count_histogram":dict(multiplicities),"rows":entries,"model_calls":0,"scoring_calls":0}
    assert not a.output.exists()
    write(a.output,panel)
    print(json.dumps({k:v for k,v in panel.items() if k!="rows"}))


if __name__=="__main__":
    main()
