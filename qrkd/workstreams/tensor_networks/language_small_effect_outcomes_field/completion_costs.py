"""Bind native per-arm clocks and allocator peaks to the 22 sealed completion hashes."""
from pathlib import Path
import json
import math
import sys
from combined import load_verified
from field import r, git_blob


def main():
    src=json.loads(Path(sys.argv[1]).read_bytes())
    members=load_verified(src["members"])
    union=load_verified(src["union"])
    r.require(len(union["cells"])==22 and union["distinct_final_pairs"]==11
              and members["gate_sha256"]==src["new_gate"]["sha256"]
              and members["postmask_source_sha256"]=="0b62af7d6b9dde5bc606dc82994b2c32698fc307c597fdce6817da331d1ace86",
              "Incomplete or unbound original operating return")
    parent=src["members"]["ref"].rsplit("/",1)[0]
    pool={r.KD:[],r.CAND:[]};sidecars=0
    def member(suffix,digest):
        matched=[v for k,v in members["files"].items() if k.endswith(suffix)]
        r.require(len(matched)==1 and matched[0]["sha256"]==digest and matched[0]["bytes"]>0,"Member differs")
    for cell in union["cells"]:
        name=cell["arm"];seq=cell["index"];seed=cell["seed"]
        receipt=r.decode(git_blob(f"{parent}/completions/pair-{seq:02d}/{name}.json",cell["complete_sha256"]))
        base=f"/escrow/seed-{seed}/{name}/"
        member(base+"complete.json",cell["complete_sha256"])
        member(base+"endpoint-0127.json",cell["endpoint_sha256"])
        r.require(len(receipt["article_sha256"])==28 and receipt["seed"]==seed and receipt["arm"]==name,
                  "Invalid completion owner")
        for i,h in enumerate(receipt["article_sha256"]):
            member(base+f"dev-step-0127/article-{i:02d}.json",h);sidecars+=1
        pool[name].append(receipt)
    r.require(sidecars==616,"Lost an article sidecar")
    out={"registry_member_count":len(members["files"]),"number_of_confirmed_sidecar_hashes":sidecars,
         "native_completion_receipts":22,"compact_sha256":src["compact"]["sha256"],
         "members_sha256":src["members"]["sha256"],"by_arm":{}}
    for arm,records in pool.items():
        row={"n":len(records)}
        for key in ("setup_wall_s","fit_wall_s","evaluation_wall_s","arm_wall_s","summed_synchronized_update_wall_s"):
            row[key]=math.fsum(r.number(rec[key]) for rec in records)
        for key in ("max_update_allocated_bytes","max_update_reserved_bytes","max_evaluation_allocated_bytes",
                    "max_evaluation_reserved_bytes"):
            row[key]=max(r.number(rec[key]) for rec in records)
        out["by_arm"][arm]=row
    out["resumed_kd_clock_scope"]=pool[r.KD][-1]["wall_scope"]
    out["clock_interpretation"]="Synchronized training update subclocks span all 127 updates per completed arm. Native fit/arm wall for the resumed KD includes its recovery segment only. Outer observer seconds already charge both physical Jobs including the first 31 updates. CUDA values are PyTorch allocator peaks."
    print(json.dumps(out,sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
