"""Apply EXT-001 D1/A1/A2 to existing development cells only."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_ext001_accounting import adjudicate, first_qualifying
from check_ext001_pilot_order import order_signal_tie

SEEDS=(127,257,521)
GRID=(64,256,1024,4096)


def compute(out):
    root=Path(__file__).resolve().parents[3]
    methods=json.loads((root/"research/specifications/extensions/EXT-001-R1.json").read_text())["methods"]
    def files(m,n=4):
        return [out/"validation"/f"mnist-{n}-{m}-{seed}.json" for seed in SEEDS]
    inputs={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for m in methods for p in files(m["id"])}
    cells={m["id"]:[json.loads(p.read_text()) for p in files(m["id"])] for m in methods}
    records={}
    for m in methods:
        mid=m["id"]
        rs=cells[mid]
        quality={q:[s for s,r in zip(SEEDS,rs) if r["shot_grid"]["levels"][str(q)]["pass_quality"]] for q in GRID}
        q=first_qualifying(quality)
        shot=rs[0]["shot_grid"]["levels"][str(q)] if q is not None else None
        rows_by_seed={s:len(c["keys"]) for s,c in zip(SEEDS,rs)}
        low_sd_teacher=[c["teacher"]["sd"]<1e-3 for c in rs]
        low_sd_student=[c["student"]["sd"]<1e-3 for c in rs]
        tiny_gradient=[c["gradient_rms"]<1e-8 for c in rs]
        collapsed=max(map(sum,(low_sd_student,low_sd_teacher,tiny_gradient)))>=2
        info=all(c["matches"] not in (0,276) and c["gradient_rms"]>0 and
                 c["signal"]["teacher"] is not None and c["signal"]["teacher_permuted"] is not None for c in rs)
        rec=dict(method=mid,quality_masks=quality,first_grid=q,first_cold=None if shot is None else shot["cold_shots"],
                 first_ten_total=None if shot is None else shot["ten_use_total"],collapsed=collapsed,informative=info,
                 sd_fail_teacher=low_sd_teacher,sd_fail_student=low_sd_student,low_raw_gradient=tiny_gradient,
                 true_signal=[v["signal"]["teacher"] for v in rs],permuted_signal=[v["signal"]["teacher_permuted"] for v in rs],
                 criterion=m["criterion"],eligible=False)
        records[mid]=rec
        if m["criterion"] in ("ANCHOR","NULL"):
            continue
        parent=cells[m["parent"]]
        assert all(c["keys"]==p["keys"] for c,p in zip(rs,parent))
        delta=[c["signal"]["teacher"]-p["signal"]["teacher"] for c,p in zip(rs,parent)]
        if m["criterion"]=="SPATIAL":
            controls=("EXT-YZ2-HS1ZZ-v1","EXT-YZ2-SHUFFLE-v1","EXT-YZ2-SPATIAL-v1")
            for i,c in enumerate(rs):
                comparators=[cells[controls[1]][i]["signal"]["teacher"]]+[cells[z][i]["classical"]["EDGE-TRIG"]["signal"]["teacher"] for z in controls]
                delta[i]=min(delta[i],c["signal"]["teacher"]-max(comparators))
        margin=-.01 if m["criterion"]=="PROJECTION" else .01
        signal=[s for s,d,c in zip(SEEDS,delta,rs) if d>=margin and c["signal"]["teacher"]>c["signal"]["teacher_permuted"]]
        rec.update(parent=m["parent"],paired_differences=delta,median_rank_signal=statistics.median(delta),
                   signal_and_permutation=signal)
        if m["criterion"]=="PROJECTION":
            parent_record=records[m["parent"]]
            status,common=adjudicate(rows_by_seed if info and parent_record["informative"] else {},parent_record["quality_masks"],quality,signal)
            pc,cc=parent_record["first_cold"],rec["first_cold"]
            pt,ct=parent_record["first_ten_total"],rec["first_ten_total"]
            rec.update(projection_decision=status,deciding_seeds=list(common),cold_ratio=None if pc is None or cc is None else pc/cc,
                       ten_use_ratio=None if pt is None or ct is None else pt/ct)
            eligible=status=="pass"
        else:
            eligible=len(signal)>=2
        rec["eligible"]=eligible and info and not collapsed and records[m["parent"]]["informative"]
    groups=defaultdict(list)
    for mid,v in records.items():
        if v["eligible"]:
            groups[v["median_rank_signal"]].append(mid)
    ordered=[]
    for score in sorted(groups,reverse=True):
        ordered.extend(order_signal_tie({m:("MNIST-step4-identical-draws-spatial-cold",records[m]["first_cold"]) for m in groups[score]},
                                       "MNIST-step4-identical-draws-spatial-cold"))
    return dict(protocol="EXT-001-D1+A1+A2/EXT-002-S1",inputs=inputs,records=records,eligible_order=ordered,nominated=ordered[:2],
                scope="MNIST development signal only; no confirmation, language nomination or final checkpoint selection")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    decision=compute(args.out)
    with (args.out/"nomination.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(decision,f,indent=1,allow_nan=False)
        f.write("\n")
    print("nominated",decision["nominated"])
