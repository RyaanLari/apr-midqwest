"""Retokenize the released 28, rebuild earliest owner windows and bind three score-free probes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["RAYON_NUM_THREADS"]="1"
from tokenizers import Tokenizer


HERE=Path(__file__).resolve().parent
SEALED=HERE.parent/"language_dev_custody"/"sealed.json"
FULL="proto001-wikitext-articles-v2/wikitext2-full-dev.jsonl"
TOKEN="spec002-language-sources-20261122T045645Z/prepared/gpt2-tokenizer/tokenizer.json"
EXCLUDE={"wikitext2:dev:row3141","wikitext2:dev:row3266"}
PROBES={"wikitext2:dev:row104":1,"wikitext2:dev:row2723":10644,"wikitext2:dev:row980":4275}


def h(data):return sha256(data).hexdigest()


def serial(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()


def build(root):
    sealed=json.loads(SEALED.read_bytes())
    full=(root/FULL).read_bytes();tok=(root/TOKEN).read_bytes()
    assert h(full)==sealed["file_sha256"][FULL] and h(tok)==sealed["file_sha256"][TOKEN]
    included={r["document_id"]:r for r in sealed["cases"]}
    source={r["document_id"]:r for r in (json.loads(line) for line in full.splitlines()) if r["document_id"] in included}
    tokenizer=Tokenizer.from_str(tok.decode("utf8")); owners=[]; owners26=[]; rows=[]; probes=[]
    steps=0
    for name in sorted(included):
        text=source[name]["text"].replace("\r\n","\n").replace("\r","\n")
        ids=tokenizer.encode(unicodedata.normalize("NFC",text),add_special_tokens=False).ids
        spec=included[name]
        assert h(serial(ids))==spec["token_ids_sha256"] and len(ids)==spec["tokens"]
        # Absolute ends 128,192,... are clipped once to n, and the final input starts at n−128.
        n=len(ids); past=1; windows=[]
        for uncut_end in range(128,n+64,64):
            end=min(n,uncut_end);start=max(0,end-128)
            if past>=end:break
            windows.append([start,end,past])
            target=PROBES.get(name,-1)
            if past<=target<end:
                predictor=target-1
                assert start<=predictor<end-1
                probes.append({"document_id":name,"target_index":target,"predictor_index":predictor,
                     "target_id":ids[target], "predictor_token_id":ids[predictor],"window_start":start,
                     "window_end_exclusive":end,"first_owned":past,"local_predictor":predictor-start,
                     "window_token_ids_sha256":h(serial(ids[start:end]))})
            owned=[[name,j] for j in range(past,end)]
            owners.extend(owned)
            if name not in EXCLUDE:owners26.extend(owned)
            past=end
        assert past==n and sum(end-first for start,end,first in windows)==n-1
        steps+=len(windows)
        rows.append({"id":name,"owned":n-1,"windows":len(windows),"window_layout_sha256":h(serial(windows))})
    assert len(owners)==118080 and len(owners26)==115741 and len(probes)==3 and len(rows)==28
    assert h(serial(owners))==sealed["ordered_owner_keys_sha256"]=="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
    assert h(serial(owners26))=="e294def784c79ca283cd7a403d7d8a8ee053adbbdb4acb6668e00872886fd8dc"
    return {"public_full_dev_sha256":h(full),"tokenizer_sha256":h(tok),"sorted_ids_sha256":h(serial(sorted(included))),
        "owners_28_sha256":h(serial(owners)),"owners_26_sha256":h(serial(owners26)),"contexts":steps,
        "articles":rows,"witnesses":probes,"model_calls":0,"protected_files":0,"scores":0}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("released_artifacts",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args();r=build(a.released_artifacts)
    if a.output:
        with a.output.open("xb") as f:f.write((json.dumps(r,indent=2)+"\n").encode())
    print(json.dumps(r["witnesses"]))
