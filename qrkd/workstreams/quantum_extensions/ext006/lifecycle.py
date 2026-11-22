"""Add initialization, held-out scoring and checkpoint serialization to measured fit loops."""
import json
import math
from pathlib import Path
import statistics
import sys

def read(p):
    return json.loads(p.read_text())

def lifecycle(root):
    cap=read(root/"capture.json")
    cold=read(root/"reuse.json")["frontiers"]
    io=read(root/"shared-reloads.json")
    fits=[read(p) for p in (root/"fits").glob("*.json")]
    result={}
    # The preparation actually captured the teacher on both development views, for the
    # independently reported teacher scores. Charge it to this evaluated-study scope.
    eval_setup=sum(c["capture_s"]+c["adapter_s"]+c["shared_tensor_write_s"]+io[tag]["tensor_file_and_checks_s"]
                   for tag,c in cap["cells"].items() if tag.endswith("-eval"))
    for dom in ("A","B"):
        f=cold[dom]
        common=f["common_data_capture_and_serialize_reload_s"]+eval_setup
        fixed=f["cache_construction_one_verified_reload_s"]
        methods={}
        for arm in ("cache","online"):
            rs=[v for v in fits if not v["replay"] and (v["domain"],v["arm"])==(dom,arm)]
            durations=[v["training_setup_s"]+v["training_loop_s"]+v["evaluation_s"]+v["serialization_s"] for v in rs]
            methods[arm]=dict(samples_seconds=durations,fit_count=len(rs),median_s=statistics.median(durations),
                              actual_sum_with_common_s=common+sum(durations)+(fixed if arm=="cache" else 0))
        c,o=(methods[u]["median_s"] for u in ("cache","online"))
        result[dom]=dict(common_s=common,cold_cache_s=fixed,methods=methods,
                         break_even_evaluated_fits=math.ceil(fixed/(o-c)) if o>c else None,
                         modeled_totals={n:dict(cache=common+fixed+n*c,online=common+n*o) for n in (1,3,9,30)})
    return dict(domains=result,measured_extra_two_evaluation_views_s=eval_setup,
                upstream="TRAIN-001 warm teacher, 24 x 16 updates/items. Original 4.8014367 s timed entire upstream harness; teacher-only duration unavailable.",
                boundary="Shared source integrity and capture/validation, one verified target creation/reload, model/optimizer setup, loop, both held-out evaluations and student state write. Excludes interpreter launch, report generation and optional invalidation experiments.")

if __name__=="__main__":
    root=Path(sys.argv[1])
    with (root/"lifecycle.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(lifecycle(root),f,indent=1,allow_nan=False)
        f.write("\n")
