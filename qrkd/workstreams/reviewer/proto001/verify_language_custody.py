"""Rebuild the language P1 custody ledger using text columns only. No model or token scoring."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import sys
import unicodedata
from pyarrow.parquet import ParquetFile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(text):
    normalized=" ".join(unicodedata.normalize("NFC",text).casefold().split())
    assert normalized
    return sha(normalized.encode())


def salt(name,domain,group):
    return hashlib.sha256(json.dumps([name,domain,group],separators=(",",":")).encode()).digest()


def bucket(name,domain,group):
    return 10000*int.from_bytes(salt(name,domain,group)[:4],"big")//2**32


def documents(domain,partition,path):
    if domain=="ptb":
        with path.open(encoding="utf8",newline="") as stream:
            for i,r in enumerate(stream,1):
                yield f"ptb:{partition}:line{i}",r.removesuffix("\n").removesuffix("\r")
        return
    table=ParquetFile(path)
    def texts():
        for block in table.iter_batches(batch_size=256,columns=["text"],use_threads=False):
            assert block.schema.names==["text"]
            yield from block.column(0).to_pylist()
    if domain=="imdb":
        for i,s in enumerate(texts()):
            yield f"imdb:published-{partition}:row{i}",s
        return
    doc=[]; start=None
    for i,line in enumerate(texts(),1):
        s=line.strip()
        heading=(len(s)>4 and s[0]==s[-1]=="=" and s[1] in " \t" and s[-2] in " \t"
                 and bool(s[1:-1].strip()) and s[1:-1].strip()[0]!="=")
        if heading:
            if doc:
                yield f"wikitext2:{partition}:row{start}","".join(doc)
            doc=[];start=i
        if start is not None:
            doc.append(line if line.endswith("\n") else line+"\n")
        else:
            assert not s
    assert i==table.metadata.num_rows and doc
    yield f"wikitext2:{partition}:row{start}","".join(doc)


def one(domain,folder,train_dir,test_dir,manifest,seen_cross):
    m=manifest["namespaces"][domain]
    grouped=defaultdict(set); ids={}; sample_text={}
    specs=[("train",train_dir),("test",test_dir)] if domain=="imdb" else [
        ("train",train_dir),("dev",train_dir),("test",test_dir)]
    selected=json.loads((folder/(domain+".selected.json")).read_bytes())
    selected_fit=set(selected["train"])|set(selected["dev"])
    for partition,location in specs:
        filename=domain+"-"+partition+(".txt" if domain=="ptb" else ".parquet")
        source=location/filename
        assert sha(source.read_bytes())==m["sources"][filename]
        for identity,text in documents(domain,partition,source):
            digest=key(text); split=partition
            if domain=="imdb" and partition=="train" and int(digest[:16],16)%10==0:
                split="dev"
            assert identity not in ids
            ids[identity]=(digest,split); grouped[digest].add(split)
            if identity in selected_fit:
                sample_text[identity]=text
        del text
    for g in grouped:
        seen_cross[g].add(domain)
    outrow=gzip.decompress((folder/(domain+".rows.jsonl.gz")).read_bytes()).splitlines()
    by_lane=defaultdict(lambda:defaultdict(list)); files=m["files"]
    assert len(outrow)==len(ids)
    seen_ids=set()
    for line in outrow:
        record=json.loads(line)
        i=record["id"]; assert i not in seen_ids; seen_ids.add(i)
        digest,split=ids[i]; all_parts=grouped[digest]
        if split=="test" and all_parts!={"test"} or split=="dev" and "train" in all_parts:
            lane="excluded_known_overlap"
        elif split=="test":
            if bucket("qrkd-PROTO001-v1-confirm-groups",domain,digest)<4000:
                lane="rep"
            else:
                b=bucket("qrkd-PROTO001-v1-confirm-lanes",domain,digest)
                lane="core" if b<6000 else "extension" if b<8000 else "transfer"
        else:
            lane=split
        assert record=={"split":split,"id":i,"content":digest,"component":digest,"lane":lane}
        by_lane[lane][digest].append(i)
    assert seen_ids==set(ids)
    for file,digest in files.items():
        assert sha((folder/file).read_bytes())==digest
    selected_groups={}; stats={}
    for lane in ("train","dev","rep","core","extension","transfer"):
        groups=by_lane[lane]
        ordered=sorted(groups,key=lambda g:(salt("qrkd-PROTO001-v1-confirm-rank",domain,g),g))
        cap=256 if lane=="train" else len(groups) if lane=="rep" else 32
        retained=ordered[:cap]
        physical=[i for g in retained for i in sorted(groups[g])]
        assert physical==selected[lane]
        selected_groups[lane]=set(retained)
        if lane in ("train","dev"):
            actual=[json.loads(x) for x in (folder/(domain+"."+lane+".jsonl")).read_bytes().splitlines()]
            assert [r["document_id"] for r in actual]==physical
            assert all(r["text"]==sample_text[r["document_id"]] and r["source_group"]==key(r["text"])
                       and r["split"]==("train" if lane=="train" else "validation") for r in actual)
        stats[lane]={"eligible_rows":sum(map(len,groups.values())),"selected_rows":len(physical),
                     "selected_groups":len(retained),"ordered_id_list_sha256":sha(json.dumps(physical,separators=(",",":")).encode())}
    assert sum(len(s) for s in selected_groups.values())==len(set.union(*selected_groups.values()))
    prior_dev_rows=sum(split=="train" and "dev" in grouped[g] for g,split in ids.values())
    return {"raw_docs":len(ids),"unique_normalized_groups":len(grouped),"ordered_lanes":stats,
            "train_rows_in_official_dev_groups":prior_dev_rows,
            "exclude_counts_by_original_split":dict(Counter(ids[i][1] for v in by_lane["excluded_known_overlap"].values() for i in v))}


if __name__=="__main__":
    base,source=map(Path,sys.argv[1:3])
    directory=base/"language"
    manifest=json.loads((directory/"language-manifest.json").read_bytes())
    ret=json.loads((base/"official-text-sources-a2"/"retrieval.json").read_bytes())["files"]
    assert manifest["code"]=="646a3dcea6785a588fe85cf164dcfbf07afe3937"
    assert len(ret)==3 and all(f["upstream_digest_verified"] and f["accepted"] for f in ret.values())
    assert all(sha((base/"official-text-sources-a2"/name).read_bytes())==meta["sha256"] for name,meta in ret.items())
    seen=defaultdict(set)
    cases={k:one(k,directory,source/"raw",base/"official-text-sources-a2",manifest,seen)
           for k in ("wikitext2","ptb","imdb")}
    assert not any(len(domains)>1 for domains in seen.values())
    assert json.loads((directory/"cross-corpus-content.json").read_bytes())=={}
    print(json.dumps({"custody_only":True,"model_calls":0,"label_columns_read":0,"score_releases":0,
                      "language_manifest_sha256":sha((directory/"language-manifest.json").read_bytes()),
                      "cross_corpus_exact_digest_count":0,"datasets":cases},indent=2))
