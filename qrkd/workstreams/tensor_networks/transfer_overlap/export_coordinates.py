"""Export co-ordinates only, with frozen evaluator prefixes and released P1 IDs."""
import argparse
import json
from pathlib import Path

import psutil
from inputs import TOKENIZER, digest, dump, normalized
from target_union import lines


def encode_ranges(indices):
    out=[]
    for x in sorted(set(indices)):
        if out and out[-1][1]==x:
            out[-1][1]+=1
        else:
            out.append([x,x+1])
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    psutil.Process().cpu_affinity([6])
    src=a.canonical/"artifacts"
    root=Path(__file__).parent
    fixture=root.parent/"eval001_g2/fixture.json"
    source=json.loads((a.raw/"sources.json").read_bytes())["input_sha256"]
    w2=src/"proto001-wikitext-articles-v2"
    g2=src/"proto001-full-train-dev-g2"
    def checked(path):
        assert digest(path.read_bytes())==source[path.relative_to(src).as_posix()]
        return path
    from tokenizers import Tokenizer
    tokpath=checked(src/"spec002-language-sources-20261122T045645Z/prepared/gpt2-tokenizer/tokenizer.json")
    assert digest(tokpath.read_bytes())==TOKENIZER
    tok=Tokenizer.from_file(str(tokpath))
    docs=lines(a.raw/"document-index.jsonl.gz")
    by_text={(x["lane"],x["normalized_sha256"]):x for x in docs}
    spans={l:lines(a.raw/f"matches-{l}.jsonl.gz") for l in (32,64)}

    def positions(d,length,donors,donor_p1=False):
        interior=set()
        complete=set()
        for row in spans[length]:
            if not any(docs[j]["lane"] in donors and (not donor_p1 or docs[j]["p1_physical"]) for j,_ in row["occ"]):
                continue
            for idx,start in row["occ"]:
                if idx==d:
                    interior.update(range(start+1,start+length))
                    complete.add(start+length-1)
        return interior,complete

    portable=[]
    p1file=checked(w2/"wikitext2.dev.jsonl")
    for line in p1file.read_bytes().splitlines():
        row=json.loads(line)
        doc=by_text["wikitext2.dev",digest(normalized(row["text"]).encode())]
        assert doc["p1_physical"]==1 and doc["source_group"]==row["source_group"]
        item={"document_id":row["document_id"],"source_group":row["source_group"],
              "normalized_text_sha256":doc["normalized_sha256"],"token_count":doc["length"],"exposures":{}}
        for L in spans:
            for source_scope in ("full_fit","p1_fit"):
                inside,endpoint=positions(doc["index"],L,{"wikitext2.train"},source_scope=="p1_fit")
                item["exposures"][f"{L}/{source_scope}"]={"owned_ranges":encode_ranges(inside),"completion_ranges":encode_ranges(endpoint)}
        portable.append(item)
    assert len(portable)==32
    dump(a.out/"w2_p1_dev_ranges.json",{"semantics":"Zero-based target-token index in full canonical document. Every range is [inclusive start, exclusive stop). Traces distinguish shared interiors with at least one matched predecessor from full L-token completions. Empty ranges mean no exposure at this resolution.",
        "selected_corpus_sha256":digest(p1file.read_bytes()),"tokenizer_sha256":TOKENIZER,"documents":portable})

    traces=[]
    cases=json.loads(fixture.read_bytes())["cases"]
    for case in cases:
        corpus=case["corpus"]
        side=case["split"]
        name=corpus+"."+side
        file=checked((w2 if corpus=="wikitext2" else g2)/f"{corpus}-full-{side}.jsonl")
        with file.open("rb") as f:
            row=next(x for line in f for x in [json.loads(line)] if x["document_id"]==case["document_id"])
        text=normalized(row["text"])
        doc=by_text[name,digest(text.encode())]
        orig=tok.encode(text,add_special_tokens=False).ids
        end=case["first_tokens"]
        assert orig[:end]==case["tokens"] and len(orig)==doc["length"] and row["source_group"]==case["corrected_component"]
        owned=set(range(1,end))
        item={"document_id":row["document_id"],"lane":name,"source_group":row["source_group"],
              "normalized_text_sha256":doc["normalized_sha256"],"owned_ranges":[[1,end]],"owned_targets":len(owned),"matches":{}}
        for L in spans:
            other={x["lane"] for x in docs if x["lane"]!=name}
            inside,ends=positions(doc["index"],L,other)
            item["matches"][str(L)]={"affected_owned_ranges":encode_ranges(inside & owned),
                                     "affected_completion_ranges":encode_ranges(ends & owned),
                                     "full_document_affected_count":len(inside),
                                     "full_document_completion_count":len(ends)}
        traces.append(item)
    counts={side:sum(z["owned_targets"] for z in traces if z["lane"].endswith("."+side)) for side in ("train","dev")}
    assert counts=={"train":54,"dev":39}
    dump(a.out/"eval001_g2_trace.json",{"source_fixture_sha256":digest(fixture.read_bytes()),"scope":"Original token prefix identified by exact source-token equality. Intersection with every other released lane. Target index zero is excluded.",
         "owned":counts,"documents":traces})


if __name__=="__main__":
    main()
