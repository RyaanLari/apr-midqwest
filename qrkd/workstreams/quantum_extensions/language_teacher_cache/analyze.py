"""Calculate measured full-update cold/warm tradeoffs and separately aggregate actual schedule sizes."""
import argparse
import json
from pathlib import Path
import math
import statistics


def analysis(root):
    d = json.loads((root/"run-01/result.json").read_bytes())
    sizes = json.loads((root/"corpus_sizes.json").read_bytes())
    cold = d["binding_s"]+sum(r["request_s"]+r["teacher_forward_s"]+r["put_fsync_s"] for r in d["captures"])
    times = {}
    for condition,rs in d["trajectories"].items():
        each = {k:[sum(step["full_update_s"] for step in v[j:j+2]) for j in (0,2)] for k,v in rs.items()}
        live,warm = [statistics.mean(each[k]) for k in ("online","cached")]
        advantage = live-warm
        times[condition]={"two_batch_passes_s":each,"avg_online_s":live,"avg_cached_s":warm,
                          "avg_full_update_speed_ratio":live/warm,
                          "cold_inclusive_break_even_reuses":None if advantage<=0 else math.ceil(cold/advantage),
                          "reuse_projection_seconds":{str(n):{"online":n*live,"cache_cold_inclusive":cold+n*warm}
                                                     for n in (1,2,5,10)}}
    by = sizes["corpora"]
    quantities={}
    for name,c in by.items():
        seeds=c["per_seed"]
        quantities[name]={"ideal_unique_row":c["hypothetical_unique_unpadded_row"],
                          "exact_all_seeds":c["unique_exact_batch_all_seeds_epochs"],
                          "per_seed_fp16_unique_bytes":[v["unique_same_batch"]["fp16_payload_bytes"] for v in seeds],
                          "per_seed_fp32_unique_bytes":[v["unique_same_batch"]["fp32_payload_bytes"] for v in seeds],
                          "lifetime_per_method_padded_positions":sum(v["all_occurrences"]["positions"] for v in seeds),
                          "lifetime_per_method_owned_targets":sum(v["owned"] for v in seeds),
                          "lifetime_per_method_steps":sum(v["updates"] for v in seeds)}
    total={kind:{fld:sum(v[kind][fld] for v in quantities.values()) for fld in
                 ("positions","fp16_payload_bytes","fp32_payload_bytes","keys")} for kind in ("exact_all_seeds","ideal_unique_row")}
    total["train_target_occurrences_all_165_fits"]=sum(v["lifetime_per_method_owned_targets"] for v in quantities.values())*11
    total["teacher_target_occurrences_150_fits"]=sum(v["lifetime_per_method_owned_targets"] for v in quantities.values())*10
    total["all_forward_position_occurrences_150_teacher_fits"]=sum(v["lifetime_per_method_padded_positions"] for v in quantities.values())*10
    total["all_logical_updates_165_fits"]=sum(v["lifetime_per_method_steps"] for v in quantities.values())*11
    assert (total["all_logical_updates_165_fits"],total["train_target_occurrences_all_165_fits"])==(2971045,1681614660)
    return {"cold_cache_exclusive_s":cold,"shared_source_verification_s":d["source_setup_s"],
            "shared_load_s":d["teacher_load_s"],"full_update":times,"storage":quantities,"total":total,
            "actual_serialized_bytes":sum(v["bytes"] for v in d["captures"]),
            "actual_median_file_read_s":statistics.median(v["file_read_s"] for v in d["reader_samples"]),
            "actual_median_verified_service_s":statistics.median(v["whole_service_s"] for v in d["reader_samples"]),
            "observed_free_bytes":sizes["observed_free_bytes"]}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    with args.out.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(analysis(args.root),f,indent=2)
        f.write("\n")
