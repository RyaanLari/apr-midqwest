"""Compare the source-pinned producer scalar and statistics paths with the independent reader."""
import hashlib
import json
import math
import subprocess
import sys
import types

import check

PRODUCER = "cae888b1ee3d242d2a62ff7bb6ef4a449e972d58"
PRODUCER_FILE = "workstreams/classical_baselines/language_small_effect_fit_signal/reduce.py"
PRODUCER_SHA = "b01f020ac8d317e74c9267cd77b5cec54515b00d7dc7b7eb8379c215d78acda0"
METRICS = {"B":"base_ce_plus_kd_per_owned_target", "H":"raw_mean_huber_nonempty_graphs",
           "A":"weighted_auxiliary_objective_contribution", "ratio":"weighted_auxiliary_divided_by_base"}
QUANTILES = ("min","median","max")


def run():
    source = subprocess.check_output(["git","show",PRODUCER+":"+PRODUCER_FILE])
    assert hashlib.sha256(source).hexdigest() == PRODUCER_SHA
    reducer = types.ModuleType("producer_fit_reducer")
    sys.modules[reducer.__name__] = reducer
    exec(compile(source, PRODUCER_FILE, "exec"), reducer.__dict__)
    wit = json.loads(check.data(check.WITNESS, reducer.WITNESS_SHA))["steps"]
    journal = [json.loads(r) for r in check.data(check.HISTORICAL, check.OLD_JOURNAL_SHA).splitlines()]
    reference = check.summarize(check.read_attempts(journal, wit)[0])
    residuals, updates = [], []
    last = None
    for row, expected in zip(journal, wit, strict=True):
        # The historical GPU journal omitted redundant mirrors present in native P8.
        row["pair_occurrences"] = len(row["values"]["relation"]["pairs"])
        row["observation"]["retry_rng_hashes"] = None
        update, error = reducer.relation_stats(row, expected, "historical")
        applied, last = reducer.amp_stats(row, expected["step"], last, "historical")
        assert applied
        updates.append(update)
        residuals.append(error)
    got = reducer.statistics(updates)
    differences = []
    for label, oracle in reference.items():
        producer = got[label]
        for field, native in METRICS.items():
            for rank, value in zip(QUANTILES, oracle["stats"][field], strict=True):
                observed = producer[native][rank]
                assert math.isclose(value, observed, rel_tol=3e-15, abs_tol=0)
                differences.append(abs(value-observed))
        for own, their in (("nonzero","positive_huber_steps"), ("steps","applied_steps"),
                           ("edges","ordered_pair_occurrences"), ("owned","owned_training_targets"),
                           ("distinct","sum_per_step_distinct_undirected_pairs"),
                           ("positive_occurrences","ordered_occurrences_on_positive_huber_steps")):
            assert oracle[own] == producer[their]
    return {"producer_source_sha256": PRODUCER_SHA, "verified_applied_native_steps":len(updates),
            "compared_statistics":len(differences), "max_abs_difference":max(differences),
            "max_native_objective_reconstruction_error":max(residuals), "native_absolute_tolerance":3e-6,
            "pilot_or_confirmation_endpoints_read":0}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
