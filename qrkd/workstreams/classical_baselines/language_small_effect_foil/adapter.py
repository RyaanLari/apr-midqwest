"""Native one-arm adapter for the preregistered conditional four-angle Gaussian foil."""

from dataclasses import asdict, replace
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

ARM = "row_l2_sparse_r1_gaussian"
STUDY = "W2-SMALL-R1-P8"
MARGIN = .0013292435495019404
ROSTER_SHA = "a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
EXACT_ROUTE_SHA = "05c47c1ced890d158caa391105ce80e7223d71b85b50e4a0ed39a379a4328c8c"
GAUSSIAN_SHA = "0b70802da6e55ed4a7ab04b1bdb9f94331286f0a38d04edc304dc2cdb68083b0"


def _pinned_bytes(path, expected):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected frozen source digest for {path}")
    return data


def _source(path, expected, module_name):
    data = _pinned_bytes(path, expected)
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None:
        raise ValueError(f"Expected frozen Python source at {path}")
    module = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), "exec"), module.__dict__)
    return module


def confirmation_prefix(roster_source, *, planned_pairs, completed_confirmation_seeds,
                        mean_effect_nats, upper95_nats, authorized_outer_seconds):
    """Check a coordinator/reviewer-verified result and an independently authorized budget.

    The caller verifies signed custody, the prospectively locked count, estimator,
    complete pair manifests, functional inputs and the actual available budget.
    The supplied completed seeds are in locked roster order.
    """
    if type(planned_pairs) is not int or not 8 <= planned_pairs <= 72:
        raise ValueError("Expected the locked independent confirmation dose of 8 to 72 complete pairs")
    values = (mean_effect_nats, upper95_nats, authorized_outer_seconds)
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError("Expected finite effect, interval endpoint and authorized separate budget")
    if not (mean_effect_nats <= upper95_nats < 0 and mean_effect_nats <= -MARGIN):
        raise ValueError("The independent confirmation foil criterion did not pass")
    if authorized_outer_seconds <= 0:
        raise ValueError("A separately authorized positive GPU budget is required")
    roster = json.loads(_pinned_bytes(roster_source, ROSTER_SHA))
    rows = roster["confirmation"][:planned_pairs]
    if roster["study_id"] != STUDY or [(r["stage"], r["index"]) for r in rows] != [
        ("confirmation", i) for i in range(1, planned_pairs + 1)
    ]:
        raise ValueError("The independent confirmation roster identity differs")
    locked_seeds = tuple(r["master_seed"] for r in rows)
    if tuple(completed_confirmation_seeds) != locked_seeds:
        raise ValueError("Independent confirmation must be complete and match its locked roster prefix")
    return locked_seeds[:8]


def _semantic_terms(native, historical, gaussian, hs, ht, window):
    student, teacher, keys = native._banks(hs, ht, window)
    pairs = [(i, j) for i, j in historical.EDGES if j < len(keys)]
    triples = [(i, j, k) for i, j, k in ((0, 1, 2), (1, 2, 3)) if k < len(keys)]
    plan = {"keys": [asdict(key) for key in keys], "pairs": pairs, "triples": triples}
    if not pairs:
        return {}, plan
    aligned = native.features.pair_features(
        teacher, student, native.features.indexed_pairs(student.keys, pairs)
    )
    raw = gaussian.relation_term(student.values, teacher.values, aligned.student_indices,
                                 aligned.teacher_indices, historical, native.baselines)
    return {"relation": raw}, plan


def bind(native, *, exact_route_source, gaussian_source, objective_source, native_route_source,
         roster_source, planned_pairs, completed_confirmation_seeds,
         mean_effect_nats, upper95_nats, authorized_outer_seconds):
    """Return (one foil actor, source receipt) for an externally released comparison.

    Use under the existing serial native fit loop. The prior native wrapper
    temporarily replaces one module hook for the duration of a single update.
    """
    allowed_seeds = confirmation_prefix(
        roster_source, planned_pairs=planned_pairs, completed_confirmation_seeds=completed_confirmation_seeds,
        mean_effect_nats=mean_effect_nats, upper95_nats=upper95_nats,
        authorized_outer_seconds=authorized_outer_seconds,
    )
    exact = _source(exact_route_source, EXACT_ROUTE_SHA, "_signed_small_effect_route")
    gaussian = _source(gaussian_source, GAUSSIAN_SHA, "_signed_four_angle_gaussian")
    native_hashes = exact.audited_native(native)
    historical = _source(objective_source, exact.OBJECTIVE_SHA, "_signed_historical_row_l2_objective")
    route = _source(native_route_source, exact.ROUTE_SHA, "_signed_historical_row_l2_route")

    def semantic_terms(n, hs, ht, window):
        return _semantic_terms(n, historical, gaussian, hs, ht, window)

    native_foil_route = route.native_with_row_l2(native, SimpleNamespace(semantic_terms=semantic_terms))

    def train_update(teacher, student, optimizer, scaler, windows, pad, spec, definitions, trial, calibration):
        if type(trial.seed) is not int or trial.seed not in allowed_seeds:
            raise ValueError("The Gaussian trial seed must be one of the first eight confirmation seeds")
        if trial.family != ARM:
            raise ValueError("The Gaussian route requires its own explicit trial identity")
        # The historical shim requires this dispatch token internally. Native
        # optimization remains unchanged and the externally logged trial keeps ARM.
        delegate = replace(trial, family="trig_r1")
        return native_foil_route.train_update(teacher, student, optimizer, scaler, windows, pad,
                                              spec, definitions, delegate, calibration)

    receipt = {
        "study": STUDY,
        "arm": ARM,
        "eligible_ordered_seeds": allowed_seeds,
        "locked_confirmation_pairs": planned_pairs,
        "authorized_outer_seconds": authorized_outer_seconds,
        "coefficient": .025,
        "calibration": None,
        "reuse_arms": ("ordinary_kd", "row_l2_sparse_r1"),
        "source_sha256": {"exact_route": EXACT_ROUTE_SHA, "gaussian": GAUSSIAN_SHA,
                          "objective": exact.OBJECTIVE_SHA, "historical_route": exact.ROUTE_SHA,
                          "roster": ROSTER_SHA, "native_lf_sha256": native_hashes},
    }
    return SimpleNamespace(train_update=train_update, evaluate=native.evaluate, arm=ARM), receipt
