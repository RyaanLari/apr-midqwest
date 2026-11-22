"""Select sealed SUR-002 training, diagnostic, and untouched-by-SUR development identities."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[3]
CFG=json.loads((ROOT/"configs/experiments/sur002_t1.json").read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def objhash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".pending")
    tmp.write_bytes((json.dumps(obj,indent=1,allow_nan=False)+"\n").encode())
    tmp.replace(path)


def streams(seed,tag):
    return int(objhash([CFG["rng_namespace"],seed,tag])[:16],16)


def build(canonical):
    a=canonical/"artifacts"
    source=a/"proto001-group-ledger-v1/vision"
    bank=a/"BANK-001-B1-MNIST-20261122"
    ledger=source/"mnist.rows.jsonl.gz"
    chosen=source/"mnist.selected.json"
    identity=json.loads((ROOT/"research/evidence/PROTO-001-G2-index.json").read_bytes())["namespaces"]["mnist"]
    assert sha(ledger)==identity["rows_sha256"] and sha(chosen)==identity["selection_sha256"]
    bmanifest=bank/"manifest.json"
    assert sha(bmanifest)=="88b2a1496257a80b5ab4ad84343c6e687130f4fddfc030eed981ac2a1d341c11"
    m=json.loads(bmanifest.read_bytes())
    old=json.loads(chosen.read_bytes())
    blocked=set()
    for split in ("fit","validation","late"):
        filename=split+".rows.json"
        assert sha(bank/filename)==m["files"][filename]["sha256"]
        blocked.update(r["idx"] for r in json.loads((bank/filename).read_bytes()))
    with gzip.open(ledger,"rt",encoding="utf8") as f:
        # The ledger includes metadata for other lanes; only source-train rows enter the work pool.
        metadata=[json.loads(line) for line in f if '"id":"train:' in line]
    rows={int(r["id"][6:]):r for r in metadata}
    excluded={rows[i]["component"] for i in blocked}
    assert len(blocked)==1408 and len(rows)==60000
    train=[i for i in old["train"] if rows[i]["component"] not in excluded]
    base_train={rows[i]["component"] for i in old["train"]}
    base_dev={rows[i]["component"] for i in old["dev"]}
    def cohort(lane,deny,role,count):
        unique={}
        for i,r in sorted(rows.items()):
            if r["lane"]==lane and r["component"] not in deny:
                unique.setdefault(r["component"],i)
        assert len(unique)>=count
        ranked=sorted(unique,key=lambda v:objhash([CFG["rng_namespace"],role,v]))
        return [unique[v] for v in ranked[:count]],len(unique)
    probes,n_probe=cohort("train",excluded|base_train,"probe",CFG["probe_rows"])
    quality,n_quality=cohort("dev",excluded|base_dev,"quality",CFG["quality_rows"])
    groups=[{rows[i]["component"] for i in s} for s in (train,probes,quality)]
    assert not any(g&excluded for g in groups) and not any(groups[i]&groups[j] for i in range(3) for j in range(i))
    generator=random.Random(streams(0,"probe-pairs"))
    pairs=[divmod(v,len(probes)) for v in generator.sample(range(len(probes)**2),CFG["probe_pairs"])]
    return {"source_selection_sha256":sha(chosen),"component_ledger_sha256":sha(ledger),"bank_manifest_sha256":sha(bmanifest),
            "excluded_bank_rows":len(blocked),"excluded_bank_components":len(excluded),"eligible_new_probe_groups":n_probe,
            "eligible_new_quality_groups":n_quality,"train":train,"probes":probes,"quality":quality,"probe_pairs":pairs,
            "component_hashes":[objhash(sorted(v)) for v in groups],"prior_access":"Common teacher trained on P1 fit pool. REP uses published training/development records; final cohort is new to SUR/P1 trials and BANK cohorts, not globally unseen."}


def schedule(cohorts,seed):
    order=list(cohorts["train"])
    random.Random(streams(seed,"order")).shuffle(order)
    g=random.Random(streams(seed,"pairs"))
    steps=[]
    for k in range(CFG["updates"]):
        ids=order[k*16:(k+1)*16]
        q=[divmod(v,16) for v in g.sample(range(256),32)]
        b=[divmod(v,4) for v in g.sample(range(16),8)]
        steps.append({"step":k+1,"ids":ids,"pairs":q,"group_pairs":b})
    assert all(len(s["ids"])==16 for s in steps)
    return steps


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    c=build(args.canonical)
    save(args.out,c)
    print("cohorts",*[len(c[k]) for k in ("train","probes","quality")],"digest",sha(args.out))
