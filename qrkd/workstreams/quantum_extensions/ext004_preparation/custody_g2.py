"""Append-only integrity repair. Bind physical training rows from IDX bytes, independently check sorted REP set."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct

import psutil
from custody import CUSTODY, CONFIG, HERE, rank, select, sha, usps

IMAGES = "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db"
LABELS = "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5"


def compact(v):
    return json.dumps(v,sort_keys=True,separators=(",",":" )).encode()


def out(path,v):
    with path.open("xb") as f:
        f.write(compact(v)+b"\n")


def verified(data,digest):
    if sha(data)!=digest:
        raise ValueError("Accession digest mismatch")
    return data


def idx(src):
    pixels=verified((src/"train-images-idx3-ubyte").read_bytes(),IMAGES)
    labels=verified((src/"train-labels-idx1-ubyte").read_bytes(),LABELS)
    assert struct.unpack(">IIII",pixels[:16])==(2051,60000,28,28) and len(pixels)==16+60000*784
    assert struct.unpack(">II",labels[:8])==(2049,60000) and len(labels)==8+60000 and set(labels[8:])==set(range(10))
    groups=[sha(pixels[i:i+784]) for i in range(16,len(pixels),784)]
    assert len(set(groups))==60000
    for blob,digest in [(pixels,IMAGES),(labels,LABELS)]:
        try: verified(blob[:-1]+bytes([blob[-1]^1]),digest)
        except ValueError: continue
        raise AssertionError("Changed source accepted")
    return groups


def tag(group):
    return "fit" if (int(rank("qrkd-PROTO001-v1-dev-groups","mnist",group)[:8],16)*10000)//2**32 < 9000 else "development"


def plan(comp,seed):
    fit=[r["rows"][0] for r in comp["fit"]]
    random.Random(seed+710011).shuffle(fit)
    return [fit[k:k+24] for k in range(0,len(fit),24)]


def main():
    import subprocess
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--canonical",type=Path,required=True)
    ap.add_argument("--usps",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    psutil.Process().cpu_affinity([2])
    args.output.mkdir(exist_ok=False)
    art=args.canonical/"artifacts"
    groups=idx(args.canonical/"data/vision/MNIST/raw")
    inputs={}
    for name,(file,digest) in CUSTODY.items():
        buf=verified((art/file).read_bytes(),digest)
        inputs[name]=json.loads(buf) if name!="pixels" else buf
    sorted_blob=b"".join(bytes.fromhex(g) for g in sorted(groups))
    assert sorted_blob==inputs["pixels"]
    old=json.loads((HERE/"components.json").read_bytes())["components"]
    bank_groups=set()
    for cohort,c in inputs["bank"]["cohorts"].items():
        path=art/CUSTODY["bank"][0]
        records=json.loads(verified((path.parent/c["rows"]).read_bytes(),inputs["bank"]["files"][c["rows"]]["sha256"]))
        assert len(records)==c["count"]
        for row in records:
            i=row["idx"]
            assert row["pixel_sha256"]==groups[i] and row["group_id"]==f"mnist/train/{i:05d}"
            bank_groups.add(i)
    exclusions={"bank":bank_groups,"base_fit":set(inputs["base"]["train"]),"base_dev":set(inputs["base"]["dev"]),
                "T1_fit":set(inputs["teacher"]["train"]),"T1_dev":set(inputs["teacher"]["dev"]),
                "ext006":{r["idx"] for cell in inputs["ext006"]["cells"].values() for r in cell["rows"]}}
    for cell in inputs["ext006"]["cells"].values():
        assert all(r["original"]==groups[r["idx"]] for r in cell["rows"])
    excluded=set().union(*exclusions.values())
    blocked_groups={groups[i] for i in excluded}
    pools={"fit":{},"development":{}}
    for i,g in enumerate(groups):
        if i not in excluded:
            pools[tag(g)][g]=[i]
    new={t:select(pool,3072 if t=="fit" else 2048,"EXT004-PREP-D1-"+t,"mnist") for t,pool in pools.items()}
    reserve,usps_meta=usps(args.usps.read_bytes(),set(groups))
    new["usps_conditional"]=reserve
    assert reserve==old["usps_conditional"]
    assert len(excluded)==len(blocked_groups)==12724
    overlap={}
    evidence={}
    for c in ("fit","development"):
        before=old[c]
        after=new[c]
        before_i={r["rows"][0] for r in before}
        after_i={r["rows"][0] for r in after}
        assert all(r["group"]==groups[r["rows"][0]] and tag(r["group"])==c for r in after)
        assert after_i.isdisjoint(excluded)
        assert {groups[i] for i in after_i}.isdisjoint(blocked_groups)
        overlap[c]={"prior_physical_rows_kept":len(before_i&after_i),"old_wrong_physical_hashes":sum(r["group"]!=groups[r["rows"][0]] for r in before),
                    "old_wrong_physical_P1_side":sum(tag(groups[i])!=c for i in before_i),
                    "eligible":len(pools[c]),"count":len(after),"new_rows_sha256":sha(compact(after)),
                    "old_rows_sha256":sha(compact(before)), "new_prior_intersections":{k:len(after_i&v) for k,v in exclusions.items()}}
        evidence[c]=[{"roster":which,"idx":r["rows"][0],"actual":groups[r["rows"][0]],"declared":r["group"],
                      "actual_side":tag(groups[r["rows"][0]])} for which,part in [("G1",before),("G2",after)] for r in part]
    assert {r["group"] for r in new["fit"]}.isdisjoint(r["group"] for r in new["development"])
    assert overlap["fit"]["old_wrong_physical_hashes"]>0 and overlap["development"]["old_wrong_physical_hashes"]>0
    seeds={}
    for seed in [*CONFIG["seeds"],*CONFIG["replication_seeds"]]:
        before,after=(plan(v,seed) for v in (old,new))
        seeds[str(seed)]={"old_batches_sha256":sha(compact(before)),"new_batches_sha256":sha(compact(after)),
                          "changed_ordered_batches":sum(a!=b for a,b in zip(before,after))}
        assert seeds[str(seed)]["changed_ordered_batches"]==128
    def queue_hash(components):
        jobs=[]
        for seed in CONFIG["seeds"]:
            arms=list(CONFIG["arms"])
            random.Random(seed+330017).shuffle(arms)
            jobs.extend({"seed":seed,"arm":a,"ordered_batches_sha256":sha(compact(plan(components,seed))),
                         "steps":128,"pairs_per_update":276} for a in arms)
        return sha(compact(jobs))
    assert queue_hash(old)=="de2c9bd90b27b0b3e0e59b1017001de4f4360a7c72c0921b22ab3bc491de7915"
    contrasts=[{"hypothesis":c["id"],"candidate":c["candidate"],"control":ref,"input_change":"G1_to_G2_all_eight_seed_schedules_and_development_population"}
               for c in CONFIG["contrasts"] for ref in c["comparators"]]
    assert len(contrasts)==46
    out(args.output/"components.json",new)
    out(args.output/"row_correction.json",evidence)
    out(args.output/"receipt.json",{"code":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "physical_IDX":IMAGES,"labels_IDX":LABELS,"physical_ordered_sha256":sha(b"".join(bytes.fromhex(g) for g in groups)),
        "REP_sorted_digest":sha(sorted_blob),"counts":overlap,"excluded":{k:len(v) for k,v in exclusions.items()},
        "excluded_union":len(excluded),"membership_sha256":sha(compact(new)),"USPS":usps_meta,"discovery_queue_G1":queue_hash(old),
        "discovery_queue_G2":queue_hash(new),"seeds":seeds,"changed_comparisons":contrasts,
        "sentinels":{"sorted_as_physical_rejected":True,"pixel_flip_rejected":True,"label_flip_rejected":True},
        "release":"pending_independent_G2_reconstruction_and_coordinator","learning_updates":0,"model_scores":0})
    print("Physical IDX binding, exclusions and all 46 contrasts verified")


if __name__=="__main__":
    main()
