"""Independently rebuild corrected EXT-004 enrollment and matched tapes from physical inputs."""
import bz2
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import struct
import subprocess
import sys

import numpy as np

REF = "f77bef3e05c1d5b4db708becc69daec2c1ef4292"
FOLDER = "workstreams/quantum_extensions/ext004_preparation/"
def h(buf):
    return sha256(buf).hexdigest()

def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()

def key(salt, domain, digest):
    return h(packed([salt, domain, digest]))

def tracked(name):
    return json.loads(subprocess.check_output(["git", "show", REF + ":" + name]))

def read(path):
    return json.loads(path.read_bytes())

def main(root, usps):
    raw = root / "artifacts"
    idir = root / "data/vision/MNIST/raw"
    image = (idir / "train-images-idx3-ubyte").read_bytes()
    label = (idir / "train-labels-idx1-ubyte").read_bytes()
    assert struct.unpack(">4I", image[:16]) == (2051,60000,28,28)
    assert struct.unpack(">2I", label[:8]) == (2049,60000)
    assert len(image)==16+784*60000 and len(label)==60008 and set(label[8:])==set(range(10))
    cfg = tracked("configs/experiments/ext004_preparation.json")
    old = tracked(FOLDER+"components.json")["components"]
    new = tracked(FOLDER+"g2/components.json")
    rec = tracked(FOLDER+"g2/receipt.json")
    correction = tracked(FOLDER+"g2/row_correction.json")
    assert (h(image),h(label))==(rec["physical_IDX"],rec["labels_IDX"])
    groups=[h(row) for row in np.frombuffer(image, np.uint8, offset=16).reshape(60000,784)]
    sset = (raw/"rep001-v1-training-groups-20261122/mnist-official-train-sha256.bin").read_bytes()
    assert len(set(groups))==60000 and sset==b"".join(map(bytes.fromhex,sorted(groups)))
    assert h(b"".join(map(bytes.fromhex,groups)))==rec["physical_ordered_sha256"]
    base=read(raw/"proto001-group-ledger-v1/vision/mnist.selected.json")
    teacher=read(raw/"train-001-t1-mnist-fixed/dataset.json")
    bank={v for c in read(raw/"BANK-001-B1-MNIST-20261122/manifest.json")["cohorts"].values() for v in c["group_hashes"]}
    blocked={i for i in range(60000) if h(f"mnist/train/{i:05d}".encode()) in bank}
    blocked.update(base["train"]+base["dev"]+teacher["train"]+teacher["dev"])
    for cell in read(raw/"EXT-006-R1-20261122/capture.json")["cells"].values():
        for v in cell["rows"]:
            assert groups[v["idx"]]==v["original"]
            blocked.add(v["idx"])
    side=["fit" if int(key("qrkd-PROTO001-v1-dev-groups","mnist",g)[:8],16)*10000 < 9000*2**32 else "development" for g in groups]
    selected={}
    for lane, n in [("fit",3072),("development",2048)]:
        pool=[i for i in range(60000) if i not in blocked and side[i]==lane]
        ordered=sorted(pool,key=lambda i:key("EXT004-PREP-D1-"+lane,"mnist",groups[i]))[:n]
        assert [{"group":groups[i],"rows":[i]} for i in ordered] == new[lane]
        for part, roster in [("G1",old[lane]),("G2",new[lane])]:
            records=[v for v in correction[lane] if v["roster"]==part]
            assert len(records)==len(roster)==n
            for v,entry in zip(records,roster):
                i=entry["rows"][0]
                assert (v["idx"],v["declared"],v["actual"],v["actual_side"])==(i,entry["group"],groups[i],side[i])
        # Ordered (index, actual label byte) commitment without using labels to rank or releasing per-row outputs.
        label_map=h(b"".join(struct.pack(">IB",i,label[8+i]) for i in ordered))
        selected[lane]={"eligible":len(pool),"selected":n,"index_label_sha256":label_map,"old_overlap":len(set(ordered)&{v["rows"][0] for v in old[lane]})}
    reserve=usps.read_bytes()
    assert h(reserve)=="3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f"
    usps_groups=defaultdict(list)
    overlaps=0; known=set(groups)
    indices=np.asarray([16*i//28 for i in range(28)])
    for j,line in enumerate(bz2.decompress(reserve).splitlines()):
        _,fields=line.split(maxsplit=1)
        cols=[entry.split(b":") for entry in fields.split()]
        assert [int(k) for k,_ in cols]==list(range(1,257))
        values=np.array([v for _,v in cols],np.float32)
        gray=np.uint8((values+np.float32(1))*np.float32(127.5)).reshape(16,16)
        digest=h(gray[np.ix_(indices,indices)].tobytes())
        if digest in known:overlaps+=1
        else:usps_groups[digest].append(j)
    picked=sorted(usps_groups,key=lambda q:key("EXT004-PREP-D1-conditional","usps",q))[:2048]
    assert new["usps_conditional"]==old["usps_conditional"]==[{"group":q,"rows":usps_groups[q]} for q in picked]
    assert h(packed(new))==rec["membership_sha256"]
    assert len(blocked)==12724 and len(usps_groups)==7291 and overlaps==0
    contrast=[(v["id"],v["candidate"],arm) for v in cfg["contrasts"] for arm in v["comparators"]]
    assert contrast==[(v["hypothesis"],v["candidate"],v["control"]) for v in rec["changed_comparisons"]]
    assert len(contrast)==len(set(contrast))==46
    queue=[]
    for seed in cfg["seeds"]+cfg["replication_seeds"]:
        tapes=[]
        for comp in (old,new):
            ids=[r["rows"][0] for r in comp["fit"]]
            random.Random(seed+710011).shuffle(ids)
            tapes.append([ids[i:i+24] for i in range(0,len(ids),24)])
        tar=rec["seeds"][str(seed)]
        assert [h(packed(t)) for t in tapes]==[tar["old_batches_sha256"],tar["new_batches_sha256"]]
        assert len(tapes[1])==128 and all(a!=b for a,b in zip(*tapes))
        if seed in cfg["seeds"]:
            arms=list(cfg["arms"]);random.Random(seed+330017).shuffle(arms)
            queue += [dict(seed=seed,arm=a,ordered_batches_sha256=h(packed(tapes[1])),steps=128,pairs_per_update=276) for a in arms]
    assert len(queue)==168 and h(packed(queue))==rec["discovery_queue_G2"]
    release=tracked(FOLDER+"g2/RELEASE.json")
    assert release["eligible_for_training"] is False and not release["official_lane_eligible"] and not cfg["nominees"]
    return {"source":REF,"physical_ids":60000,"prior_exclusions":len(blocked),"groups":selected,"old_and_new_bindings_verified":10240,"usps_unique":len(usps_groups),"usps_reserve_groups":len(picked),"exact_cross_domain_image_matches":overlaps,"discovery_seed_jobs":len(queue),"matched_seed_tapes":16,"corrected_comparisons":len(contrast),"queue_sha256":h(packed(queue)),"membership_sha256":h(packed(new)),"protected_scores":0,"USPS_label_fields_decoded":0}
if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
