"""Regression for native token-flat vs window-subtotal rounding. Read-only, no P8 data."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import math
import re
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUNDLE = HERE.parent / "language_small_effect_blinding"
sys.path.insert(0, str(BUNDLE))
import blind
import receive
from test_blind import fixture, smoke

BEFORE = "2a5dcb917c82d9b3432a8d39c2c556f184eb13d6"
HISTORICAL = "fcc2b681:handoff/language-utility-v1/peer/native-analysis.zip"
HISTORICAL_SHA = "511b73f6ded9181ec9ea68aa9ad17a1bcd72c655d60e5d141381f152438522a5"
AFTER_AGGREGATE = "394f7f281f9ac2d6596face2b1fbf30c56d9627a4fe916e7aaea8ec11492c728"


def blob(ref):
    return subprocess.check_output(["git", "show", ref], cwd=ROOT)


def native_record(ref, windows):
    record = fixture(ref, "fixture", 0)
    fields = record["articles"][0]["per_article"]
    flat = math.fsum(x for window in windows for x in window)
    grouped = math.fsum(math.fsum(window) for window in windows)
    fields["total_nll"] = flat
    fields["documents"][0]["nll_sum"] = grouped
    fields["mean_nll"] = flat / fields["valid_tokens"]
    numbers = [row["per_article"]["total_nll"] for row in record["articles"]]
    record["nll_sum"] = math.fsum(numbers)
    record["mean_nll"] = record["nll_sum"] / 118080
    return record, sum(map(Fraction.from_float, numbers)), flat, grouped


def must_refuse(check, error):
    try:
        check()
    except error:
        return
    raise AssertionError("Invalid or formerly invalid fixture passed")


def historical():
    raw = blob(HISTORICAL)
    assert sha256(raw).hexdigest() == HISTORICAL_SHA
    unequal = count = 0
    with ZipFile(BytesIO(raw)) as z:
        for name in z.namelist():
            if not re.search(r"/dev-step-0127/article-\d+\.json$", name):
                continue
            fields = json.loads(z.read(name))["per_article"]
            flat = fields["total_nll"]
            grouped = fields["documents"][0]["nll_sum"]
            count += 1
            if flat != grouped:
                assert math.nextafter(flat, grouped) == grouped
                unequal += 1
    assert (count, unequal) == (84, 2)
    return {"archived_articles": count, "unequal_at_one_neighbor": unequal,
            "archive_sha256": HISTORICAL_SHA}


def main():
    original = {}
    old_file = BUNDLE.relative_to(ROOT).as_posix() + "/blind.py"
    exec(compile(blob(BEFORE + ":" + old_file), "frozen_receiver", "exec"), original)
    ref_raw = (BUNDLE / "reference.json").read_bytes()
    ref = blind.known(ref_raw, blind.REFERENCE_SHA)
    n = ref["articles"][0]["owned"]
    # Real evaluator's 127-owned-token segmentation. Unused synthetic tokens have zero NLL.
    windows = [
        ([1., 2.**-53], [2.**-53], -1),
        ([1., 3.*2.**-53], [3.*2.**-54], 1),
        ([1., 1. + 2.**-52], [1. + 2.**-52], -1),
    ]
    for first, second, expected_direction in windows:
        tokens = first + [0.] * (127 - len(first)) + second
        tokens += [0.] * (n - len(tokens))
        groups = [tokens[i:i+127] for i in range(0, n, 127)]
        record, authoritative, flat, grouped = native_record(ref, groups)
        assert math.copysign(1, grouped - flat) == expected_direction and flat != grouped
        assert math.nextafter(flat, grouped) == grouped
        must_refuse(lambda: original["endpoint"](record, "fixture", ref), original["Invalid"])
        assert blind.endpoint(record, "fixture", ref) == authoritative
        equal = deepcopy(record)
        equal["articles"][0]["per_article"]["documents"][0]["nll_sum"] = flat
        assert original["endpoint"](equal, "fixture", ref) == authoritative
        assert blind.endpoint(equal, "fixture", ref) == authoritative
    record, authoritative, _, _ = native_record(ref, [[1.]])
    for invalid in (-1., math.inf, math.nan, math.nextafter(math.nextafter(1., 0.), 0.),
                    math.nextafter(math.nextafter(1., math.inf), math.inf)):
        bad = deepcopy(record)
        bad["articles"][0]["per_article"]["documents"][0]["nll_sum"] = invalid
        must_refuse(lambda: blind.endpoint(bad, "fixture", ref), blind.Invalid)
    assert receive.file_source() == AFTER_AGGREGATE
    thresholds = blob("ff526e8:workstreams/reviewer/language_small_effect/thresholds.json")
    base = smoke(ref_raw, thresholds)
    return {"previous_source_commit": BEFORE, "current_source_aggregate_sha256": AFTER_AGGREGATE,
            "historical_lu1": historical(), "original_rejects_three_native_rounding_witnesses": True,
            "both_directions_preserve_exact_flat_fraction": True,
            "two_neighbors_including_binade_boundary_nan_inf_negative_rejected": True,
            "frozen_core_regression": base, "p8_private_files_accessed": 0}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
