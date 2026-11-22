"""Independent, image-only verification of the PROTO-001 official vision custody ledger."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

CODE="78c172e48c33049e0eb0729c55f98fbf3f6bc3e2"
REP="37bc1d2046666372964db1931c0e6165dd8b165b"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def blob(rev,path):
    return subprocess.check_output(["git","show",rev+":"+path])


def group_digest(salt,dataset,key):
    # These protocol literals are ASCII and exclude JSON metacharacters.
    return hashlib.sha256(f'["{salt}","{dataset}","{key}"]'.encode("ascii")).digest()


def lane(dataset,key,partition,training):
    def bucket(salt):
        value=int(group_digest(salt,dataset,key).hex()[:8],16)
        return value*10000//4294967296
    if partition=="train":
        return "dev" if bucket("qrkd-PROTO001-v1-dev-groups")>=9000 else "train"
    if key in training:
        return "excluded_known_overlap"
    if bucket("qrkd-PROTO001-v1-confirm-groups")<4000:
        return "rep"
    x=bucket("qrkd-PROTO001-v1-confirm-lanes")
    return ("core" if x<6000 else "extension" if x<8000 else "transfer")


def vision_rows(root,folder,name,meta):
    records=[json.loads(s) for s in gzip.decompress((folder/(name+".rows.jsonl.gz")).read_bytes()).splitlines()]
    observed=json.loads((folder/(name+".selected.json")).read_bytes())
    raw_rows=[]; train=set(); counters=Counter()
    for source,expected in meta["sources"].items():
        raw=(root/source).read_bytes()
        assert sha(raw)==expected
        if name=="mnist":
            magic,count,h,w=struct.unpack(">IIII",raw[:16])
            assert magic==2051 and (h,w)==(28,28)
            stride=h*w; start=16; assert len(raw)==start+count*stride
            split="test" if "t10k" in source else "train"
        else:
            # Parse only the length-delimited raw pixel area of this fixed known
            # binary. Neither the embedded Python objects nor labels are decoded.
            count=10000; stride=3072
            length_prefix=(count*stride).to_bytes(4,"little")
            marker=b"T"+length_prefix
            start=raw.index(marker)+5
            assert raw.index(marker)==raw.rindex(marker) and raw[start+count*stride:start+count*stride+2]==b"tb"
            split="test" if "test_batch" in source else "train"
        view=memoryview(raw)
        for j in range(count):
            index=counters[split]; counters[split]+=1
            key=sha(view[start+j*stride:start+(j+1)*stride])
            raw_rows.append((f"{split}:{index:05d}",key,split))
            if split=="train":
                train.add(key)
    assert len(raw_rows)==len(records)==meta["rows"]
    groups={}; by_lane={}
    for (identity,key,split),record in zip(raw_rows,records,strict=True):
        expected_lane=lane(name,key,split,train)
        assert record=={"id":identity,"split":split,"content":key,"component":key,"lane":expected_lane}
        groups.setdefault(key,[]).append(identity)
        by_lane.setdefault(expected_lane,{}).setdefault(key,[]).append(identity)
    # Verify exact no duplicate or cross-partition pixel group in these versions.
    assert max(map(len,groups.values()))==1
    selected_ids={}
    summaries={}
    for kind,group_ids in by_lane.items():
        cap={"train":8192,"dev":2048,"rep":len(groups),"core":2048,"extension":2048,"transfer":2048}[kind]
        order=sorted(group_ids,key=lambda g:(group_digest("qrkd-PROTO001-v1-confirm-rank",name,g),g))
        ids=[int(identity.split(":")[1]) for g in order[:cap] for identity in sorted(group_ids[g])]
        assert ids==observed[kind]
        selected_ids[kind]=set(ids)
        summaries[kind]={"eligible":len(group_ids),"selected":len(ids),
              "ordered_numeric_ids_u32be_sha256":sha(b"".join(i.to_bytes(4,"big") for i in ids)),
              "ordered_component_bytes_sha256":sha(b"".join(bytes.fromhex(g) for g in order[:cap]))}
    assert not selected_ids["train"]&selected_ids["dev"]
    test_lanes=["rep","core","extension","transfer"]
    assert sum(len(selected_ids[k]) for k in test_lanes)==len(set.union(*(selected_ids[k] for k in test_lanes)))
    assert all(sha((folder/name).read_bytes())==digest for name,digest in meta["files"].items())
    return {"total_rows_rehashed":len(records),"source_partitions":dict(counters),"selection":summaries,
            "candidate_and_protected_lane_files":meta["files"]}


def main():
    root,folder=map(Path,sys.argv[1:3])
    manifest=(folder/"vision-manifest.json").read_bytes()
    m=json.loads(manifest)
    assert m["code"]==CODE and m["labels_decoded"]==m["model_calls"]==m["scored_examples"]==0
    for path,digest in m["source_sha256"].items():
        assert sha(blob(CODE,path.replace(chr(92),"/")))==digest
    result={name:vision_rows(root,folder,name,m["namespaces"][name]) for name in ("mnist","cifar10")}
    cfg=json.loads(blob(REP,"configs/experiments/rep_vision_queue_v1.json"))
    ns={"__file__":"workstreams/reproduction/rep001/queue.py","__name__":"frozen_queue"}
    exec(compile(blob(REP,"workstreams/reproduction/rep001/queue.py"),"frozen_queue.py","exec"),ns)
    trials=list(ns["trials"](cfg))
    assert len({t["trial_id"] for t in trials})==len(trials)==92
    assert all(t["epochs"]==10 for t in trials)
    for name in ("mnist","cifar10"):
        grid={(t["name"],t["student_seed"]) for t in trials if t["dataset"]==name and t["role"]=="student"}
        assert grid=={(arm,seed) for arm in cfg["arms"] for seed in cfg["student_seeds"]}
    packed=json.dumps(trials,separators=(",",":"),sort_keys=True).encode("ascii")
    output={"verified_group_ledger_code":CODE,"source_vision_manifest_sha256":sha(manifest),"namespaces":result,
            "scored_examples":0,"model_calls":0,"labels_decoded":0,"registered_rep_code":REP,
            "expanded_92_recipes_compact_sorted_json_sha256":sha(packed),
            "arms":list(cfg["arms"]),"student_seeds":cfg["student_seeds"],"teacher_seed":cfg["teacher_seed"],
            "epochs":cfg["epochs"],"datasets":list(cfg["datasets"])}
    print(json.dumps(output,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
