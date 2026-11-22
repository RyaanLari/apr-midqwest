"""Derive a score-free corrected fixture from published training/development text and custody."""
import argparse
import gzip
import hashlib
import json
import re
import tarfile
import unicodedata
from pathlib import Path

from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[3]
OLD="imdb:published-train:row16"
CANON_MANIFEST="a28404a9536be2cc4cee6e390dd6e7e0aac74d76a30fc01837f3cfdea21a50d1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bind(path,expected):
    with path.open("rb") as f:
        h=hashlib.file_digest(f,"sha256").hexdigest()
    assert h==expected,(path,h,expected)
    return h


def read(path):
    return json.loads(path.read_bytes())


def key(text):
    return sha(" ".join(unicodedata.normalize("NFC",text).casefold().split()).encode())


def canon(text):
    return unicodedata.normalize("NFC",text.replace("\r\n","\n").replace("\r","\n"))


def ledger_rows(path,prefixes):
    with gzip.open(path,"rt",encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            if row["id"].startswith(prefixes):
                yield row


def raw_rows(path):
    for batch in ParquetFile(path).iter_batches(batch_size=512,columns=["text"],use_threads=False):
        yield from batch.column(0).to_pylist()


def published_movies(archive,hashes):
    # Read only published-training movie URLs and review bodies. Identify originals by normalized text.
    names={}
    urls={}
    with tarfile.open(archive,"r|gz") as f:
        for member in f:
            f.members.clear()
            url=re.fullmatch(r"aclImdb/train/urls_(pos|neg)\.txt",member.name)
            review=re.fullmatch(r"aclImdb/train/(pos|neg)/(\d+)_\d+\.txt",member.name)
            if not (url or review):
                continue
            body=f.extractfile(member).read().decode("utf8")
            if url:
                urls[url[1]]=body.splitlines()
            else:
                h=key(body)
                if h in hashes:
                    names.setdefault(h,[]).append((review[1],int(review[2])))
    return {h:sorted({"imdb-title:"+re.search(r"tt\d+",urls[c][i])[0] for c,i in names[h]}) for h in hashes}


def select(canonroot):
    a=canonroot/"artifacts"
    src=a/"spec002-language-sources-20261122T045645Z"
    imdb=a/"proto001-imdb-movie-groups-v2"
    wiki=a/"proto001-wikitext-articles-v2"
    v1=a/"proto001-group-ledger-v1/language"
    g2=read(ROOT/"research/evidence/PROTO-001-G2-index.json")["namespaces"]
    hashes={"source_manifest":bind(src/"manifest.json",CANON_MANIFEST)}
    manifest=read(src/"manifest.json")
    hashes["retrieval"]=bind(src/"retrieval.json",manifest["retrieval"]["sha256"])
    retrieval=read(src/"retrieval.json")
    paths={"imdb":imdb/"ledger/imdb.rows.jsonl.gz","ptb":v1/"ptb.rows.jsonl.gz",
           "wikitext2":wiki/"wikitext2.rows.jsonl.gz"}
    groups={}
    for dataset,path in paths.items():
        hashes[dataset+"_group_ledger"]=bind(path,g2[dataset]["rows_sha256"])
        prefixes={"imdb":("imdb:published-train:",),"ptb":("ptb:train:","ptb:dev:"),
                  "wikitext2":("wikitext2:train:","wikitext2:dev:")}[dataset]
        groups[dataset]={r["id"]:r for r in ledger_rows(path,prefixes)}
    tokenpath=src/"prepared/gpt2-tokenizer/tokenizer.json"
    hashes["tokenizer"]=bind(tokenpath,retrieval["tokenizer.json"]["sha256"])
    tokenizer=Tokenizer.from_file(str(tokenpath))
    prepared={}
    for ds in groups:
        for split in ("train","dev"):
            f=src/"prepared"/f"{ds}-{split}.jsonl"
            hashes[f.name]=bind(f,manifest["corpora"][ds]["prepared_splits"][split]["sha256"])
            with f.open(encoding="utf8") as stream:
                prepared[ds,split]={r["document_id"]:r for r in map(json.loads,stream)}
    ids=sorted((r["id"] for r in groups["imdb"].values() if r["lane"]=="dev" and r["id"] in prepared["imdb","dev"]),
               key=lambda s:int(s.rsplit("row",1)[1]))
    selected=next(i for i in ids if len(tokenizer.encode(canon(prepared["imdb","dev"][i]["text"]),add_special_tokens=False).ids)>=15)
    cases=read(ROOT/"workstreams/classical_baselines/language_model_check/protocol.json")["cases"]
    parentmap=read(wiki/"legacy-to-article.json")
    retained_wiki=read(ROOT/"research/evidence/custody/v2/wikitext2/manifest.json")
    hashes["legacy_to_parent"]=bind(wiki/"legacy-to-article.json",retained_wiki["crosswalk_sha256"])
    source_cases=[]
    wanted_imdb={int(s.rsplit("row",1)[1]) for s in (selected,OLD,"imdb:published-train:row0")}
    hashes["imdb-train.parquet"]=bind(src/"raw/imdb-train.parquet",retrieval["imdb-train.parquet"]["sha256"])
    transport_imdb={i:text for i,text in enumerate(raw_rows(src/"raw/imdb-train.parquet")) if i in wanted_imdb}
    movie_hashes={key(t) for t in transport_imdb.values()}
    archive=imdb/"aclImdb_v1.tar.gz"
    hashes["published_movie_archive"]=bind(archive,"c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe")
    movies=published_movies(archive,movie_hashes)
    for c in cases:
        ds,split=c["corpus"],c["split"]
        doc_id=selected if c["document_id"]==OLD else c["document_id"]
        d=prepared[ds,split][doc_id]
        g=groups[ds][parentmap[doc_id]["parent"] if ds=="wikitext2" else doc_id]
        native=d["text"]
        if ds=="imdb":
            original=transport_imdb[int(doc_id.rsplit("row",1)[1])]
            assert movies[key(original)]==g["provenance"]
        elif ds=="ptb":
            f=src/"raw"/f"ptb-{split}.txt"
            hashes[f.name]=bind(f,retrieval[f.name]["sha256"])
            with f.open(encoding="utf8",newline="") as h:
                original=h.readline().removesuffix("\n").removesuffix("\r")
        else:
            f=src/"raw"/f"wikitext2-{split}.parquet"
            hashes[f.name]=bind(f,retrieval[f.name]["sha256"])
            start=parentmap[doc_id]["parent_first_row"]
            end=parentmap[doc_id]["parent_last_row"]
            rows=[t if t.endswith("\n") else t+"\n" for i,t in enumerate(raw_rows(f),1) if start<=i<=end]
            article="".join(rows)
            assert article.startswith(native) and key(article)==g["content"]
            original=article[:len(native)]
        assert original==native and key(native)==d["source_group"] and g["lane"]==split
        ids_full=tokenizer.encode(canon(native),add_special_tokens=False).ids
        source_cases.append({"corpus":ds,"split":split,"document_id":doc_id,"first_tokens":c["first_tokens"],
                "tokens":ids_full[:c["first_tokens"]],"full_token_count":len(ids_full),
                "text_sha256":sha(canon(native).encode()),"normalized_content":key(native),
                "parent_article":parentmap[doc_id] if ds=="wikitext2" else None,
                "corrected_component":g["component"],"provenance":g.get("provenance",[]),"lane":g["lane"]})
    assert len({r["corrected_component"] for r in source_cases})==len({r["normalized_content"] for r in source_cases})==6
    for ds in ("wikitext2","imdb"):
        assert not (set(source_cases[[r["corpus"] for r in source_cases].index(ds)]["provenance"]) &
                    set(next(r["provenance"] for r in source_cases if r["corpus"]==ds and r["split"]=="dev")))
    old=groups["imdb"][OLD]
    earlier=next(r for r in ledger_rows(v1/"imdb.rows.jsonl.gz",("imdb:published-train:",)) if r["id"]==OLD)
    overlap=[r["id"] for r in groups["imdb"].values() if r["split"]=="train" and set(r["provenance"])&set(old["provenance"])]
    assert old["lane"]=="excluded_known_overlap" and earlier["lane"]=="dev" and overlap and movies[key(transport_imdb[16])]==old["provenance"]
    return {"replacement":selected,"eligible_original_dev_rows":len(ids),"earlier_eligible_candidates":ids[:ids.index(selected)],
            "rule":"first numeric published-training row eligible in corrected dev and original SPEC-002 dev with >=15 GPT-2 tokens",
            "original_row":{"id":OLD,"old_component":earlier["component"],"old_lane":earlier["lane"],"corrected":old,
                            "same_movie_preliminary_train_ids":overlap},"inputs_sha256":hashes,"cases":source_cases}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=select(args.canonical)
    args.output.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(result["replacement"],[(c["document_id"],c["full_token_count"]) for c in result["cases"]])
