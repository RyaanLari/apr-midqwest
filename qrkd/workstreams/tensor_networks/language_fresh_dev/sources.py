"""Read only public ID registries, released train/validation articles and the pinned tokenizer."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unicodedata
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"transfer_overlap"))
from inputs import normalized, TOKENIZER
from tokenizers import Tokenizer
import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()


class Source:
    def __init__(self,artifacts):
        self.artifacts = artifacts
        self.checked = {}

    def verify(self,path,expected=None):
        raw=path.read_bytes()
        actual=sha(raw)
        if expected is not None and actual!=expected:
            raise ValueError(f"Changed input: {path}")
        label=path.relative_to(self.artifacts).as_posix() if path.is_relative_to(self.artifacts) else path.relative_to(ROOT).as_posix()
        self.checked[label]=actual
        return raw

    def released(self,rel,expected=None):
        return self.verify(self.artifacts/rel,expected)

    def record(self,rel):
        return json.loads(self.verify(ROOT/rel))


def rows(raw):
    return [json.loads(line) for line in raw.splitlines()]


def sources(artifacts):
    src=Source(artifacts)
    bound=src.record("research/evidence/SPEC-002-W2.json")
    w="proto001-wikitext-articles-v2/"
    orig="proto001-group-ledger-v1/language/"
    manifest=json.loads(src.released(w+"manifest.json",bound["source_manifest_sha256"]))
    v2=manifest["namespace"]["files"]
    v1=src.record("research/evidence/custody/v1/language/language-manifest.json")["namespaces"]["wikitext2"]["files"]
    def registers(prefix,files):
        identity=json.loads(src.released(prefix+"wikitext2.selected.json",files["wikitext2.selected.json"]))
        content=rows(gzip.decompress(src.released(prefix+"wikitext2.rows.jsonl.gz",files["wikitext2.rows.jsonl.gz"])))
        return identity,{r["id"]:r for r in content}
    old,oldreg=registers(orig,v1)
    chosen,reg=registers(w,v2)
    oldmap=json.loads(src.released(w+"legacy-to-article.json",manifest["crosswalk_sha256"]))
    bank=json.loads(src.released(w+"bank-prefix-audit.json",manifest["bank_audit_sha256"]))
    packed=src.record("workstreams/tensor_networks/eval001_g2/fixture.json")
    review=src.record("workstreams/reviewer/spec002_w2/results.json")
    oldval=src.record("workstreams/tensor_networks/language_dev_custody/sealed.json")
    g1=json.loads(src.released("eval-001-g1-gpt2-replay/inputs.json","9e4ef33372ed413c43d98e1612a8dadf38d61c0240c2926f031f79de62706a34"))
    src.released("spec002-language-sources-20261122T045645Z/prepared/gpt2-tokenizer/tokenizer.json",TOKENIZER)
    tok=Tokenizer.from_file(str(artifacts/"spec002-language-sources-20261122T045645Z/prepared/gpt2-tokenizer/tokenizer.json"))
    seen=defaultdict(set)
    def add(reason,ids):
        for ident in ids:
            assert ident.startswith(("wikitext2:train:","wikitext2:dev:"))
            seen[ident].add(reason)
    for split in ("train","dev"):
        add("corrected_selected_"+split,chosen[split])
        mapped=[oldmap[x]["parent"] for x in old[split]]
        add("legacy_selected_"+split+"_parent",mapped)
    add("consumed_W2_LU1_validation",[r["document_id"] for r in oldval["cases"]])
    for cohort,data in bank["cohorts"].items():
        add("BANK_"+cohort+"_parent",[item["parent"] for item in data["items"]])
    add("packed_SPEC_EVAL",[oldmap[r["document_id"]]["parent"] for r in packed["cases"] if r["corpus"]=="wikitext2"])
    add("G1_resource_model_prefix",[oldmap[r["document_id"]]["parent"] for r in g1["documents"]])
    add("legacy_heading_custody_diagnostic",[review["internal_row_13398_parent"]])
    tokens={}; docs={}
    for split,source_split in (("train","train"),("dev","validation")):
        rs=rows(src.released(w+f"wikitext2-full-{split}.jsonl",bound["full_"+split+"_sha256"]))
        capped=rows(src.released(w+f"wikitext2.{split}.jsonl",bound["train_dev_subset_sha256"][split]))
        assert [r["document_id"] for r in capped]==chosen[split]
        assert len(rs)==(600 if split=="train" else 60)
        by_id={r["document_id"]:r for r in rs}
        assert len(by_id)==len(rs) and all(by_id[r["document_id"]]==r for r in capped)
        for r in rs:
            ident=r["document_id"]; meta=reg[ident]
            text=normalized(r["text"])
            content=sha(" ".join(text.casefold().split()).encode())
            assert r["split"]==source_split and r["source_group"]==meta["content"]==content
            token_ids=tok.encode(text,add_special_tokens=False).ids
            assert len(token_ids)>1 and max(token_ids)<65536
            tokens[ident]=np.asarray(token_ids,dtype="<u2")
            docs[ident]={"document_id":ident, "source_split":source_split, "group":r["source_group"],
                         "component":meta["component"],"canonical_text_sha256":sha(text.encode()),
                         "title_keys":meta["provenance"],"source_rows":[oldmap[ident]["parent_first_row"],oldmap[ident]["parent_last_row"]],
                         "tokens":len(token_ids), "owned_targets":len(token_ids)-1,
                         "token_ids_sha256":sha(canonical(token_ids))}
    assert set(seen)<=set(tokens) and all(k in seen for k in docs if docs[k]["source_split"]=="validation")
    protected={}
    for label,db in (("v1",oldreg),("v2",reg)):
        for lane in ("rep","core","extension","transfer"):
            rr=[v for v in db.values() if v["lane"]==lane]
            if label=="v1":
                # Legacy public rows carry content/component but no title field.
                # Their public split-qualified parent provides the corrected title key.
                rr=[{**r,"provenance":reg[oldmap[r["id"]]["parent"]]["provenance"]} for r in rr]
            protected[label+"/"+lane]=rr
    return src,bound,docs,tokens,seen,protected,reg


def foreign_exposure(src):
    prefix="transfer-overlap-t1-20261122/"
    hashes=src.record("workstreams/tensor_networks/transfer_overlap/raw_inventory.json")["files"]
    def ledger(name):
        return rows(gzip.decompress(src.released(prefix+name,hashes[name]["sha256"])))
    # Only fields that identify W2 or an enrolled foreign P1 donor are needed.
    index=ledger("document-index.jsonl.gz")
    hit=defaultdict(list)
    for r in ledger("matches-64.jsonl.gz"):
        donors=[(index[i],o) for i,o in r["occ"] if not index[i]["lane"].startswith("wikitext2.") and index[i]["p1_physical"]]
        for i,off in r["occ"]:
            if index[i]["lane"]=="wikitext2.train" and donors:
                hit[index[i]["source_group"]].append({"token_offset":off,"token_sha256":r["token_sha256"],
                    "donor_lanes":sorted({d["lane"] for d,_ in donors})})
    return hit
