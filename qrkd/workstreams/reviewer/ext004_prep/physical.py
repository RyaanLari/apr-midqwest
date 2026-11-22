"""Reconstruct MNIST physical row keys directly from verified standard IDX bytes without labels."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

H=lambda b:hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rank(s,g):
    return H(json.dumps([s,"mnist",g],separators=(",",":")).encode())
def audit(can,ref):
    arch=can/"artifacts";data=(can/"data/vision/MNIST/raw/train-images-idx3-ubyte").read_bytes()
    assert H(data)=="ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db" and struct.unpack(">4I",data[:16])==(2051,60000,28,28)
    digest=[H(data[16+i*784:16+(i+1)*784]) for i in range(60000)]
    flat=(arch/"rep001-v1-training-groups-20261122/mnist-official-train-sha256.bin").read_bytes()
    assert flat==b"".join(bytes.fromhex(k) for k in sorted(digest)) and len(set(digest))==60000
    base=read(arch/"proto001-group-ledger-v1/vision/mnist.selected.json")
    t=read(arch/"train-001-t1-mnist-fixed/dataset.json")
    bank={h for m in read(arch/"BANK-001-B1-MNIST-20261122/manifest.json")["cohorts"].values() for h in m["group_hashes"]}
    old={i for i in range(60000) if H(f"mnist/train/{i:05d}".encode()) in bank}
    old.update(base["train"]+base["dev"]+t["train"]+t["dev"])
    for cell in read(arch/"EXT-006-R1-20261122/capture.json")["cells"].values():
        old.update(row["idx"] for row in cell["rows"])
    pools={"fit":[],"development":[]}; assigned={}
    for i,key in enumerate(digest):
        group="fit" if 10000*int(rank("qrkd-PROTO001-v1-dev-groups",key)[:8],16)//2**32<9000 else "development"
        assigned[i]=group
        if i not in old:pools[group].append((rank("EXT004-PREP-D1-"+group,key),key,i))
    record=json.loads(subprocess.check_output(["git","show",ref+":workstreams/quantum_extensions/ext004_preparation/components.json"]))
    rows={};nwrong=0
    for group,n in (("fit",3072),("development",2048)):
        derived=sorted(pools[group])[:n];frozen=record["components"][group]
        ids=[r["rows"][0] for r in frozen]; first=ids[0];wrong=sum(r["group"]!=digest[i] for r,i in zip(frozen,ids))
        nwrong+=wrong;rows[group]={"n":n,"wrong_physical_digest":wrong,"frozen_rows_wrong_p1_bucket":sum(assigned[i]!=group for i in ids),
            "overlap_with_correct_selection":len(set(ids)&{r[2] for r in derived}),"correct_ordered_rows_sha256":H(json.dumps([a[2] for a in derived],separators=(",",":")).encode()),
            "correct_unique_available":len(pools[group]),"first_frozen_row":first,"first_frozen_digest":frozen[0]["group"],"actual_first_row_digest":digest[first],"first_correct_row":derived[0][2],"excluded_indices_selected":len(old&set(ids))}
    return {"ref":ref,"original_train_sha256":H(data),"verified_sorted_set_sha256":H(flat),"physical_index_to_sorted_position_digest_matches":sum(k==v for k,v in zip(digest,sorted(digest))),"excluded_prior_rows":len(old),"rows":rows,"wrong_associations":nwrong,"protected_inputs":0}
if __name__=="__main__":print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2]),indent=2))
