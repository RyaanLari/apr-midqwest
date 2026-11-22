"""Adjudicate reuse and expose physical cold, marginal, and end-to-end costs."""
import csv

from common import *


def analyze(args):
    capture=read(args.out/"capture.json")
    fits=[read(p) for p in sorted((args.out/"fits").glob("*.json"))]
    regular=[r for r in fits if not r["replay"]]
    assert len(regular)==51 and len(fits)==52
    index={(r["domain"],r["arch"],r["seed"],r["arm"]):r for r in regular}
    groups=[{z["original"] for z in v["rows"]} for v in capture["cells"].values()]
    assert all(not (g&h) for i,g in enumerate(groups) for h in groups[:i])
    reloads=read(args.out/"shared-reloads.json")
    comparisons=[];frontiers={}
    def weights(r):
        assert sha256(args.out/r["model_file"])==r["file_sha256"]
        return torch.load(args.out/r["model_file"],weights_only=True)
    for domain in DOMAINS:
        cache_runs=[v for v in regular if v["domain"]==domain and v["arm"]=="cache"]
        for r in cache_runs:
            a=(domain,r["arch"],r["seed"])
            o=index[a+("online",)]
            assert r["initial_sha256"]==o["initial_sha256"] and r["schedule_sha256"]==o["schedule_sha256"]
            same_predictions=all(r["final_eval"][v]["predictions"]==o["final_eval"][v]["predictions"] for v in DOMAINS)
            cache,online_state=weights(r),weights(o)
            delta=max(float((cache[k]-online_state[k]).abs().max()) for k in cache)
            assert same_predictions and delta<=2e-6
            comparisons.append(dict(domain=domain,arch=r["arch"],seed=r["seed"],max_param_diff=delta,
                                    bitwise_state_match=r["final_state_sha256"]==o["final_state_sha256"],same_predictions=same_predictions,
                                    abs_update_loss_difference_max=max(abs(v["loss"]-w["loss"]) for v,w in zip(r["trace"],o["trace"])),
                                    target_service_cache_s=r["training_target_s"],target_service_online_s=o["training_target_s"]))
        meta=capture["cells"][domain+"-fit"];cache=meta["caches"][QUANTUM_TARGET]
        assert sha256(args.out/cache["file"])==cache["sha256"]
        same=reloads[domain+"-fit"]
        common=(capture["source_s"]+capture["weight_load_and_verify_s"]+meta["capture_s"]+meta["adapter_s"]+
                meta["shared_tensor_write_s"]+same["tensor_file_and_checks_s"])
        construction=cache["context_s"]+cache["generate_s"]+cache["write_s"]+same["cache_reloads_s"][QUANTUM_TARGET]
        recorded_online=[index[(domain,r["arch"],r["seed"],"online")] for r in cache_runs]
        cs=statistics.median(r["training_target_s"] for r in cache_runs)
        os=statistics.median(r["training_target_s"] for r in recorded_online)
        ctotal=statistics.median(r["training_loop_s"] for r in cache_runs)
        ototal=statistics.median(r["training_loop_s"] for r in recorded_online)
        probes=meta["service_probes"]
        measured={n:dict(teacher_service_cache_s=construction+n*cs,teacher_service_online_s=n*os,
                         cold_shared_plus_median_fit_cache_s=common+construction+n*ctotal,
                         cold_shared_plus_median_fit_online_s=common+n*ototal) for n in (1,3,9,30)}
        frontiers[domain]=dict(common_data_capture_and_serialize_reload_s=common,cache_construction_one_verified_reload_s=construction,
                               cache_generation_s=cache["generate_s"],median_service_per_32_updates_cache_s=cs,
                               median_service_per_32_updates_online_s=os,median_fit_loop_cache_s=ctotal,median_fit_loop_online_s=ototal,
                               service_break_even_fits=math.ceil(construction/(os-cs)) if os>cs else None,
                               loop_break_even_fits=math.ceil(construction/(ototal-ctotal)) if ototal>ctotal else None,
                               actual_cache_fits=len(cache_runs),actual_cache_hits=sum(r["cached_occurrences"] for r in cache_runs),
                               actual_online_scalar_evaluations=sum(r["online_scalar_oracle_calls"] for r in recorded_online),
                               directly_measured_actual_fit_loops_cache_s=sum(r["training_loop_s"] for r in cache_runs),
                               directly_measured_actual_fit_loops_online_s=sum(r["training_loop_s"] for r in recorded_online),
                               median_probe_warm_s={k:statistics.median(v[k]["median_warm_s"] for v in probes) for k in ("cache","online","fresh_cnn_online")},
                               forecast_totals=measured)
    rep=next(r for r in fits if r["replay"]);orig=index[("A","D",SEEDS[0],"cache")]
    assert rep["final_state_sha256"]==orig["final_state_sha256"]
    assert all(rep["final_eval"][d]["logits_sha256"]==orig["final_eval"][d]["logits_sha256"] for d in DOMAINS)
    rows=[]
    for r in regular:
        for d in DOMAINS:
            q=r["final_eval"][d]
            rows.append(dict(train=r["domain"],eval=d,arch=r["arch"],parameters=r["parameters"],seed=r["seed"],arm=r["arm"],
                             hits=q["hits"],count=q["count"],mean_ce=q["mean_ce"],training_loop_s=r["training_loop_s"],
                             target_s=r["training_target_s"],mean_training_update_ms=1000*r["training_loop_s"]/32))
    with (args.out/"quality.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(args.out/"reuse.json",dict(code=git("rev-parse","HEAD"),comparisons=comparisons,frontiers=frontiers,deterministic_replay=True,
                                    physical_runs=len(fits),logical_fits=len(regular),all_optimizer_steps=32*len(fits),
                                    shared_training_capture_teacher_rows=512,fit_total_wall_s=sum(v["training_loop_s"] for v in fits),
                                    peak_training_working_set_bytes=max(v["peak_process_working_set_bytes"] for v in fits),
                                    cache_payloads_unchanged_after_all_fits=True))
