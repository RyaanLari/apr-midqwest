"""Identity-only choices, reproducible before any REV-002 learning or SUR-002 quality access."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

HERE=Path(__file__).resolve().parent
def dig(b):return hashlib.sha256(b).hexdigest()
def compact(x):return json.dumps(x,sort_keys=True,separators=(",",":")).encode()
def read(p):return json.loads(p.read_bytes())
def blob(ref,p):return json.loads(subprocess.check_output(["git","show",ref+":"+p]))
def main(root):
    cfg=read(HERE/"protocol.json")
    data=(root/"data/vision/MNIST/raw/train-images-idx3-ubyte").read_bytes()
    assert dig(data)=="ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db"
    g=[dig(data[16+i*784:16+(i+1)*784]) for i in range(60000)]
    assert len(set(g))==60000
    art=root/"artifacts"
    selections=read(art/"proto001-group-ledger-v1/vision/mnist.selected.json")
    used=set(selections["train"]+selections["dev"])
    teacher=read(art/"train-001-t1-mnist-fixed/dataset.json")
    used.update(teacher["train"]+teacher["dev"])
    bank={h for c in read(art/"BANK-001-B1-MNIST-20261122/manifest.json")["cohorts"].values() for h in c["group_hashes"]}
    used.update(i for i in range(60000) if dig(f"mnist/train/{i:05d}".encode()) in bank)
    for cell in read(art/"EXT-006-R1-20261122/capture.json")["cells"].values():used.update(v["idx"] for v in cell["rows"])
    s=blob("4f80e6e","workstreams/tensor_networks/sur002/cohorts.json")
    for lane in ("train","probes","quality"):used.update(s[lane])
    e=blob("f77bef3","workstreams/quantum_extensions/ext004_preparation/g2/components.json")
    for lane in ("fit","development"):used.update(i for row in e[lane] for i in row["rows"])
    fit=[int(dig(compact(["qrkd-PROTO001-v1-dev-groups","mnist",d]))[:8],16)*10000<9000*2**32 for d in g]
    rows={}
    for lane,limit in cfg["population"].items():
        eligible=(i for i in range(60000) if i not in used and fit[i]==(lane!="quality"))
        pick=sorted(eligible,key=lambda i:dig(compact(["REV-002-R1",lane,g[i]])))[:limit]
        assert len(pick)==limit
        rows[lane]=pick
        used.update(pick)
    tapes={}
    for seed in cfg["seeds"]:
        ids=rows["fit"].copy(); rng=random.Random(f"REV-002-R1/data/{seed}")
        batches=[]
        for epoch in range(2):
            ids=rows["fit"].copy();rng.shuffle(ids)
            batches.extend(ids[k:k+16] for k in range(0,512,16))
        pair_rng=random.Random(f"REV-002-R1/pairs/{seed}")
        pairs=[pair_rng.sample(range(256),32) for batch in batches]
        assert len(batches)==64
        tapes[str(seed)]={"batches":dig(compact(batches)),"pairs":dig(compact(pairs))}
    probe_pairs=random.Random("REV-002-R1/heldout-pairs").sample(range(32*32),64)
    return {"physical_ids":rows,"group_digests":{k:[g[i] for i in v] for k,v in rows.items()},"schedules":tapes,"probe_pair_flat_indices":probe_pairs,"data_sha256":dig(data),"label_reads":0}
if __name__=="__main__":print(json.dumps(main(Path(sys.argv[1])),indent=2))
