"""Independent W2 transport, source-group, token and previously executed document checks."""
import gzip
import hashlib
import itertools
import json
import os
from collections import Counter,defaultdict
from pathlib import Path
import sys
os.environ["RAYON_NUM_THREADS"]="1"
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"proto001"))
from verify_language_custody import sha,key,salt,bucket


def records(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(s) for s in f]


def main(store):
    source=store/"spec002-language-sources-20261122T045645Z"/"raw"
    output=store/"proto001-wikitext-articles-v2"
    m=json.loads((output/"manifest.json").read_bytes())
    tok_path=source/"tokenizer.json"
    assert sha(tok_path.read_bytes())==m["tokenizer_sha256"]
    tok=Tokenizer.from_file(str(tok_path))
    ids=lambda text:tok.encode(text,add_special_tokens=False).ids
    cross={}; texts={}; corners={}; assigned={}; summary={}
    lane_map=defaultdict(lambda:defaultdict(list))
    old_indices={}; groups_by_title=defaultdict(set)
    for split in ("train","dev","test"):
        path=(source if split!="test" else store/"proto001-group-ledger-v1"/"official-text-sources-a2")/("wikitext2-"+split+".parquet")
        assert sha(path.read_bytes())==m["namespace"]["sources"][path.name]
        lines=ParquetFile(path).read(columns=["text"],use_threads=False).column(0).to_pylist()
        def title(s):
            words=s.strip().split()
            return len(words)>=3 and words[0]==words[-1]=="=" and not words[1].startswith("=")
        broad=[i for i,line in enumerate(lines) if title(line)]
        starts=[i for i in broad if (i==0 or not lines[i-1].strip()) and i+1<len(lines) and not lines[i+1].strip()]
        assert not any(line.strip() for line in lines[:starts[0]])
        docid=lambda i:f"wikitext2:{split}:row{i+1}"
        def assemble(lo,hi):
            return "".join(s if s.endswith("\n") else s+"\n" for s in lines[lo:hi])
        inside=[i+1 for i in broad if i not in starts]
        totals=[]
        for idx,i in enumerate(starts):
            end=starts[idx+1] if idx+1<len(starts) else len(lines)
            identity=docid(i); full=assemble(i,end); content=key(full); subject=key(lines[i].strip()[1:-1].strip())
            groups_by_title[subject].add(content)
            lane=split
            if split=="test":
                v=bucket("qrkd-PROTO001-v1-confirm-lanes","wikitext2",content)
                lane=("rep" if bucket("qrkd-PROTO001-v1-confirm-groups","wikitext2",content)<4000
                      else "core" if v<6000 else "extension" if v<8000 else "transfer")
            expected=dict(id=identity,split=split,content=content,component=content,lane=lane,provenance=["wikitext2-title:"+subject])
            assigned[identity]=expected
            lane_map[lane][content].append(identity)
            for j in broad:
                if i<=j<end:
                    cross[docid(j)]=dict(parent=identity,parent_first_row=i+1,parent_last_row=end)
            if split!="test":
                texts[identity]=full
                totals.append(len(ids(full))-1)
        before=[i+1 for i in broad]
        assert inside==m["partitions"][split]["inside_article_rows"]
        a={"whole":len(starts),"legacy":len(broad),"internal_shape_rows":inside}
        if split!="test":
            prior=[]
            for i,end in zip(broad,broad[1:]+[len(lines)]):
                legacy=assemble(i,end)
                old_indices[docid(i)]=(sha(legacy.encode()),len(ids(legacy)))
                prior.append(old_indices[docid(i)][1]-1)
            a.update(tokens=sum(totals),legacy_tokens=sum(prior))
            assert sum(totals)==m["partitions"][split]["full_corpus"]["gpt2_targets_without_specials"]
            assert sum(prior)==m["partitions"][split]["v1_gpt2_targets_without_specials"]
            released=records(output/("wikitext2-full-"+split+".jsonl"))
            assert len(released)==len(starts) and [r["document_id"] for r in released]==[docid(i) for i in starts]
            assert all(r["text"]==texts[r["document_id"]] and r["source_group"]==key(r["text"]) for r in released)
        summary[split]=a
    assert all(len(x)==1 for x in groups_by_title.values()) and len(groups_by_title)==len(assigned)==720
    assert set(summary["train"]["internal_shape_rows"]).issuperset({13398})
    witness=cross["wikitext2:train:row13398"]["parent"]
    assert "Somerset County Cricket Club in 2009" in texts[witness].splitlines()[0]
    assert json.loads((output/"legacy-to-article.json").read_bytes())==cross
    ledger=[json.loads(z) for z in gzip.decompress((output/"wikitext2.rows.jsonl.gz").read_bytes()).splitlines()]
    assert len(ledger)==720 and all(r==assigned[r["id"]] for r in ledger)
    sel={}
    for lane,gr in lane_map.items():
        ranked=sorted(gr,key=lambda g:(salt("qrkd-PROTO001-v1-confirm-rank","wikitext2",g),g))
        k=256 if lane=="train" else len(ranked) if lane=="rep" else 32
        sel[lane]=[doc for g in ranked[:k] for doc in sorted(gr[g])]
    assert sel==json.loads((output/"wikitext2.selected.json").read_bytes())
    v1=json.loads((store/"proto001-group-ledger-v1"/"language"/"wikitext2.selected.json").read_bytes())
    for lane in ("train","dev"):
        material=records(output/("wikitext2."+lane+".jsonl"))
        assert [r["document_id"] for r in material]==sel[lane] and all(r["text"]==texts[r["document_id"]] for r in material)
    bank=store/"BANK-001-B1-WIKITEXT-20261122-R2"
    cohort={}
    for name in ("fit","validation","late","trajectory"):
        seq=json.loads((bank/(name+".prefixes.json")).read_bytes())
        cohort[name]=set()
        for r in seq:
            ident=r["document_id"]; parent=cross[ident]["parent"]; actual=texts[parent]
            assert sha(actual.encode())==r["text_sha256"] and ids(actual)[:len(r["prefix"])]==r["prefix"]
            cohort[name].add(parent)
    assert all(not (x&y) for x,y in itertools.combinations(cohort.values(),2))
    g1=json.loads((store/"eval-001-g1-gpt2-replay"/"inputs.json").read_bytes())
    g1rows=[]
    for row,used in zip(g1["documents"],g1["input_token_ids"]):
        ident=row["document_id"]; parent=cross[ident]["parent"]
        canonical=ids(texts[parent])
        assert canonical[:len(used)]==used and row["token_count_in_document"]==old_indices[ident][1]
        g1rows.append({"old_id":ident,"parent":parent,"recorded":len(used),"full_tokens_v1":row["token_count_in_document"],"full_tokens_v2":len(canonical)})
    packed=json.loads((store/"eval001-gpt2-packed-fp64-20261122T052420Z"/"packed_evaluation.json").read_bytes())
    projected=[]
    for row in packed["selection"]:
        if row["corpus"]=="wikitext2":
            ident=row["document_id"]; expected=ids(texts[cross[ident]["parent"]])
            assert expected[:len(row["selected_ids"])]==row["selected_ids"] and len(expected)==row["document_token_count"]
            projected.append(ident)
    assert len(set(projected))==2 and sum(r["recorded"] for r in g1rows)==2048
    return {"partitions":summary,"legacy_ids_crosswalk":len(cross),"whole_ids":len(assigned),"internal_row_13398_parent":witness,
            "source_groups_or_titles_cross_partitions":0,"cohort_doc_counts":{k:len(v) for k,v in cohort.items()},
            "cohort_pairwise_intersections":0,"selected_overlap_with_v1":{k:len(set(v1[k])&set(v)) for k,v in sel.items()},
            "actual_g1_doc_tokens":g1rows,"packed_wikitext_ids":projected,"official_test_tokenizations":0,"model_calls":0,"releases":0}


if __name__=="__main__":
    print(json.dumps(main(Path(sys.argv[1])),indent=2))
