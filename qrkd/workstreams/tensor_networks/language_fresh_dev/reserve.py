"""Reserve a score-blind fitting-origin W2 cohort from identified public article groups."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

for _key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","RAYON_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import psutil
from sources import ROOT, canonical, foreign_exposure, sha, sources
from spans import direct_replay, exercise, graph


FREEZE="e7cd97d"
def rank(key):
    return sha(("W2-FRESHDEV-PREP-v1\n"+key).encode("utf-8"))


def article_keys(doc):
    return ({"id:"+doc["document_id"],"fold:"+doc["group"],"component:"+doc["component"],
             "exact:"+doc["canonical_text_sha256"]}|{"title:"+v for v in doc["title_keys"]})


def registered_keys(row):
    return ({"id:"+row["id"],"fold:"+row["content"],"component:"+row["component"]}
            |{"title:"+v for v in row["provenance"]})


def dump(path,value):
    path.write_bytes((json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",type=Path)
    p.add_argument("output",type=Path,help="New receipt directory.")
    p.add_argument("--cpu",type=int,default=6)
    args=p.parse_args()
    proc=psutil.Process()
    assert args.cpu in proc.cpu_affinity()
    proc.cpu_affinity([args.cpu])
    start=time.perf_counter()
    begin=datetime.now(timezone.utc).isoformat()
    synthetic=exercise()
    src,bound,docs,tokens,seen,protected,reg=sources(args.artifacts.resolve())
    assert {"corrected_selected_train","corrected_selected_dev","legacy_selected_train_parent",
            "legacy_selected_dev_parent","packed_SPEC_EVAL","G1_resource_model_prefix","legacy_heading_custody_diagnostic",
            "BANK_trajectory_parent","BANK_late_parent","BANK_fit_parent","BANK_validation_parent",
            "consumed_W2_LU1_validation"} == set.union(*seen.values())
    foreign=foreign_exposure(src)
    edges,search=graph(tokens)
    adjacent=defaultdict(dict)
    for (a,b),(n,(l,r,h)) in edges.items():
        adjacent[a][b]={"distinct_matching_64_spans":n,"offset":l,"donor_offset":r,"token_sha256":h}
        adjacent[b][a]={"distinct_matching_64_spans":n,"offset":r,"donor_offset":l,"token_sha256":h}
    prior=defaultdict(set)
    for ident in seen:
        for key in article_keys(docs[ident]):
            prior[key].add(ident)
    prkeys={lane:set().union(*(registered_keys(r) for r in rows)) for lane,rows in protected.items()}
    on_record=set(seen)
    for ident, doc in docs.items():
        if any(k in prior for k in article_keys(doc)):
            on_record.add(ident)
    excluded={}
    all_hits=Counter()
    past_counts=Counter(reason for reasons in seen.values() for reason in reasons)
    pool=[]
    for ident,doc in docs.items():
        if doc["source_split"]!="train":
            continue
        keys=article_keys(doc);why={}
        if ident in seen:
            why["historical_selection_or_use"]=sorted(seen[ident])
        aliases=sorted(set().union(*(prior[k] for k in keys if k in prior))-{ident})
        if aliases:
            why["historical_alias"]=aliases
        overlaps={lane:sorted(k.split(":",1)[0] for k in keys&pk) for lane,pk in prkeys.items() if keys&pk}
        if overlaps:
            why["public_protected_metadata_intersection"]=overlaps
        hits={other:x for other,x in sorted(adjacent[ident].items()) if other!=ident and other in on_record}
        if hits:
            why["exact_64_W2_donor"]=hits
        if doc["group"] in foreign:
            why["exact_64_P1_other_corpus"]=foreign[doc["group"]]
        if why:
            excluded[ident]=why
            all_hits.update(why.keys())
        else:
            pool.append(ident)
    ranked=sorted(pool,key=lambda k:(rank(k),k.encode()))
    sel=[]; used=set(); blocked={}
    for ident in ranked:
        keys=article_keys(docs[ident])
        clash=keys&used
        nearby={k:x for k,x in adjacent[ident].items() if k in sel}
        if clash or nearby:
            blocked[ident]={"alias_fields":sorted({k.split(":",1)[0] for k in clash}),"exact_64":nearby}
        else:
            sel.append(ident)
            used.update(keys)
        if len(sel)==28:
            break
    assert len(set(sel))==len(sel) and set(sel).isdisjoint(on_record)
    direct=direct_replay(tokens,sel,on_record)
    assert direct["selected_to_W2_donor_pairs"]==direct["selected_to_selected_pairs"]==0
    # Count every target once in rank order, then ascending absolute token index.
    owners=[(k,i) for k in sel for i in range(1,docs[k]["tokens"])]
    totals=sum(docs[k]["tokens"] for k in sel)
    assert len(owners)==totals-len(sel)
    cases=[{**docs[k],"rank_sha256":rank(k),"target_start_inclusive":1,
            "target_stop_exclusive":docs[k]["tokens"]} for k in sel]
    hist={name:sorted(k for k,r in seen.items() if name in r) for name in sorted(past_counts)}
    portable={"protocol":"W2-FRESHDEV-PREP-v1","source_dataset":"Salesforce/wikitext/wikitext-2-raw-v1",
              "upstream_revision":bound["source_revision"],"published_source_split":"train",
              "source_file":"proto001-wikitext-articles-v2/wikitext2-full-train.jsonl","source_sha256":bound["full_train_sha256"],
              "tokenizer_sha256":bound["tokenizer_sha256"],"rank_rule":"sha256(UTF8('W2-FRESHDEV-PREP-v1' + LF + native_article_id))",
              "ordered_ids_sha256":sha(canonical(sel)),"ordered_owner_keys_sha256":sha(canonical(owners)),
              "ordered_article_record_sha256":sha(canonical(cases)),"owned_targets":len(owners),"token_count":totals,
              "cases":cases,"articles":len(sel),"fewer_than_28":len(sel)<28}
    # A score-free metadata table, enough to trace direct exclusions without reconstructing texts.
    history={"reason_to_articles":hist,"source_counts":dict(sorted(past_counts.items())),
             "unique_historical_or_enrolled_articles":len(seen),"historical_plus_alias_donors":len(on_record),
             "direct_public_protected_registry_counts":{k:len(v) for k,v in protected.items()},
             "candidate_exclusions":dict(sorted(excluded.items())),"reason_counts_nonexclusive":dict(all_hits),
             "candidate_pair_dedup_before_cutoff":blocked,"eligible_after_external_donors":len(ranked),
             "eligible_id_set_sha256":sha(canonical(sorted(ranked))),"historical_sources_sha256":src.checked}
    receipt={"rule_commit":subprocess.check_output(["git","rev-parse",FREEZE],cwd=ROOT,text=True).strip(),
             "code_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
             "started_utc":begin,"completed_utc":datetime.now(timezone.utc).isoformat(),"wall_s":time.perf_counter()-start,
             "affinity":proc.cpu_affinity(),"peak_working_set_bytes":getattr(proc.memory_info(),"peak_wset",None),
             "primary":search,"independent_W2_exact_byte_crosscheck":direct,"synthetic_collision_boundary":synthetic,
             "selected_articles":len(sel),"owned_targets":len(owners),"historical_fit_or_dev":len(seen),
             "excluded_training_articles":len(excluded),"eligible_after_external_screens":len(ranked),
             "selected_cross_foreign_P1_64_matches":sum(len(foreign.get(docs[k]["group"],())) for k in sel),
             "model_calls":0,"protected_payloads_opened":0,"development_scores":0}
    args.output.mkdir(parents=True,exist_ok=False)
    for filename,obj in (("roster.json",portable),("exclusions.json",history),("checks.json",receipt)):
        dump(args.output/filename,obj)
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
