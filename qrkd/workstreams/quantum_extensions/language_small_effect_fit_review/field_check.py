"""Reconcile compact P8 fitting-only release with independent roster, init bytes and graph census."""
import hashlib
import json
import math
import subprocess
import sys

import check
from compare_source import METRICS, PRODUCER_SHA, QUANTILES

INIT = "fa34bb2:workstreams/tensor_networks/language_small_effect_roster/initialization.json"
INIT_SHA = "f91bcd06ccaa3c6f6dc874f30e6475108240ec369d5165e60274113fba4d45a4"
PROTOCOL = "43407ad0d905a6d1b2ddf94600a7ff99a88d9d71"
FIXED_TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"


def get(ref, expected):
    data = subprocess.check_output(["git","show",ref])
    assert hashlib.sha256(data).hexdigest() == expected
    return json.loads(data)


def is_sha(x):
    return type(x) is str and len(x) == 64 and all(v in "0123456789abcdef" for v in x)


def coherent(hist, counts, n):
    assert hist["applied_steps"] == n * counts["steps"]
    assert hist["owned_training_targets"] == n * counts["owned"]
    assert hist["ordered_pair_occurrences"] == n * counts["edges"]
    assert hist["sum_per_step_distinct_undirected_pairs"] == n * counts["distinct"]
    assert hist["empty_graph_steps"] == 0
    assert hist["positive_huber_steps"] + hist["nonempty_zero_huber_steps"] == hist["applied_steps"]
    q = hist["positive_huber_steps"]
    assert 3*q <= hist["ordered_occurrences_on_positive_huber_steps"] <= 4*q
    for key in METRICS.values():
        v = [hist[key][rank] for rank in QUANTILES]
        assert all(math.isfinite(z) and z >= 0 for z in v) and v == sorted(v)
    assert (hist[METRICS["H"]]["min"] == 0) == bool(hist["nonempty_zero_huber_steps"])
    assert hist[METRICS["H"]]["max"] <= .5 and hist[METRICS["B"]]["min"] > 0
    for rank in QUANTILES:
        assert math.isclose(hist[METRICS["H"]][rank]/40, hist[METRICS["A"]][rank], rel_tol=3e-15)


def verify(ref, out_sha, expected_status_sha):
    assert is_sha(out_sha) and is_sha(expected_status_sha)
    status_sha = "d5f82c83276f15fa01068d7badaf5cabc7bcc263b27185cac14d87a089541c9b"
    assert expected_status_sha == status_sha
    public = get("a5b959a64123d3cccdf5e2bd74ed76523183980c:"
                 "handoff/language-small-effect-v1/peer/audit/postlock-pilot/public-status.json",status_sha)
    assert public["status"] == "complete" and public["pairs_completed"] == 8
    assert public["arms_completed"] == 16 and public["physical_attempts_precharged"] == 2032
    fitting = [entry for entry in public["sealed_arms"] if entry["arm"] == "row_l2_sparse_r1"]
    field = get(ref,out_sha)
    field_ref, separator, filename = ref.rpartition("/")
    assert separator and filename == "fit-only.json"
    process_sha = "f216cb3a678631e85f35acb1143477510bf6afc173d147b2504be124fe3113cd"
    process = get(field_ref + "/PROCESS.json", process_sha)
    assert process["packet"] == "W2-SMALL-R1-P8-FIT" and process["stage"] == "complete"
    assert process["source_sha256"] == PRODUCER_SHA and process["compact_sha256"] == out_sha
    assert process["exit_code"] == process["model_loads"] == process["scores_or_checkpoint_reads"] == 0
    assert process["job_active_processes_at_exit"] == 0 and process["inner_reducer_cost"] == field["reducer_cost"]
    assert process["independently_authenticated_native_status_sha256"] == expected_status_sha
    runtime = process["observed_native_interpreter"]
    assert runtime["affinity"] == [8] and runtime["exact_argument_match"] and runtime["pid"] > 0
    assert process["job_total_cpu_s"] <= process["authorized_cpu_s"] == 30
    assert process["confirmation_full_job_overlap_wall_s"] == process["elapsed_process_tree_s"]
    assert field["study"] == "W2-SMALL-R1-P8-FIT" and field["protocol"] == PROTOCOL
    assert field["input"]["reducer_sha256"] == PRODUCER_SHA
    assert field["input"]["score_free_native_status_sha256"] == expected_status_sha
    assert field["input"]["fit_tape_sha256"] == FIXED_TAPE
    assert field["input"]["count_lock_sha256"] == "1ac2946a8ec3ba43d9058ea12b4336663e435e4449eaabe36c3d5ecfd56f8610"
    assert field["input"]["fit_witness_sha256"] == "837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
    for file, expected in field["input"]["native_code_sha256"].items():
        assert file in ("contract.py","fit.py","run_pilot.py")
        check.data("handoff/language-small-effect-v1/runner/"+file, expected)
    assert len(field["input"]["native_code_sha256"]) == 3
    roster_sha = "a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
    assert field["input"]["roster_sha256"] == roster_sha
    roster = json.loads(check.data(check.ROSTER, roster_sha))["pilot"]
    initial = get(INIT, INIT_SHA)["rows"][:8]
    assert field["windows_inclusive_applied_steps"] == {k:list(v) for k,v in check.SECTIONS.items()}
    assert (field["relation_coefficient"],field["base_temperature"],field["base_output_kd_weight"]) == (.025,2,.5)
    assert field["full_parameter_gradient_norm_recorded"] is field["full_parameter_update_norm_recorded"] is False
    census = check.main()["historical_one_seed"]
    total, records = field["total"], field["per_seed"]
    assert len(records) == 8
    origins = []
    for r, master, init, seal in zip(records, roster, initial, fitting, strict=True):
        assert r["seed"] == seal["seed"] and r["initialization_sha256"] == seal["initialization_sha256"]
        assert r["fit_attempts_sha256"] == seal["fit_attempts_sha256"]
        assert seal["physical_attempts"] == seal["scientific_updates"] == 127 and seal["verified_amp_skips"] == 0
        assert seal["owned_training_targets"] == seal["physical_training_target_presentations"] == 32976
        assert seal["relation_occurrences"] == 507
        assert r["seed"] == master["master_seed"] == init["master_seed"]
        assert r["initialization_sha256"] == init["native_student_tensor_sha256"]
        assert is_sha(r["fit_receipt_sha256"]) and is_sha(r["fit_attempts_sha256"]) and r["fit_attempts_bytes"] > 0
        origins.extend((r["fit_receipt_sha256"],r["fit_attempts_sha256"]))
        assert r["applied_targets"] == r["physical_target_presentations"] == 32976
        assert r["precharged_attempts"] == 127 and r["verified_amp_skips"] == []
        assert 0 <= r["max_native_objective_reconstruction_abs"] <= 3e-6
        for k, stats in r["windows"].items():
            coherent(stats,census[k],1)
    assert len(set(origins)) == 16
    assert total["precharged_training_attempts"] == 8*127 and total["verified_amp_skips"] == 0
    assert total["applied_owned_training_targets"] == total["physical_training_target_presentations"] == 8*32976
    for k, grouped in total["applied_step_weighted_windows"].items():
        coherent(grouped,census[k],8)
        subs = [r["windows"][k] for r in records]
        for key in grouped:
            if type(grouped[key]) is int:
                assert grouped[key] == sum(s[key] for s in subs)
        for key in METRICS.values():
            assert (min(x[key]["min"] for x in subs), max(x[key]["max"] for x in subs)) == (grouped[key]["min"], grouped[key]["max"])
            assert min(x[key]["median"] for x in subs) <= grouped[key]["median"] <= max(x[key]["median"] for x in subs)
    pooled = total["applied_step_weighted_windows"]
    return {"field":ref,"field_sha256":out_sha,"origin_status_sha256":expected_status_sha,
            "initialization_digest_matches":8,"signed_native_training_sources":3,"journal_digests_matched_to_native_terminal":8,"distinct_receipt_and_journal_digests":16,
            "applied_treatment_updates":1016,"treatment_charged_attempts":1016,"treatment_AMP_skips":0,
            "owned_training_targets":263808,"edge_occurrences":4056,"distinct_within_steps":3040,
            "empty_graph_steps":pooled["all"]["empty_graph_steps"],"positive_huber_steps":pooled["all"]["positive_huber_steps"],
            "recorded_zero_huber_steps":pooled["all"]["nonempty_zero_huber_steps"],
            "pooled_base_median":pooled["all"][METRICS["B"]]["median"],
            "pooled_raw_huber_median":pooled["all"][METRICS["H"]]["median"],
            "pooled_weighted_auxiliary_median":pooled["all"][METRICS["A"]]["median"],
            "pooled_auxiliary_to_base_median":pooled["all"][METRICS["ratio"]]["median"],
            "pooled_auxiliary_to_base_range":[pooled["all"][METRICS["ratio"]][q] for q in ("min","max")],
            "section_auxiliary_to_base_medians":{s:pooled[s][METRICS["ratio"]]["median"] for s in ("first","middle","last")},
            "max_native_objective_reconstruction_abs":max(r["max_native_objective_reconstruction_abs"] for r in records),
            "external_process_sha256":process_sha,"process_tree_wall_s":process["elapsed_process_tree_s"],
            "process_tree_cpu_s":process["job_total_cpu_s"],"external_read_bytes":process["job_io_read_bytes"],
            "external_native_pid":runtime["pid"],"external_affinity":runtime["affinity"],
            "training_or_scoring":False,"cost":field["reducer_cost"],"raw_p8_fit_journals_locally_available":False,"scientific_endpoints_read":0}


if __name__ == "__main__":
    print(json.dumps(verify(*sys.argv[1:]), indent=2))
