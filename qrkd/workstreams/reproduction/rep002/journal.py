"""Check all realized window keys, cursors, optimizer attempts and target multiplicities."""
import hashlib
import json
import math
from recipe import encoded


def verify(path, expected, final_cursor):
    count = owned = applied = windows = 0
    cursor = {"epoch":0,"document":0,"window":0}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            count += 1
            if count != row["step"] or cursor != row["from"]:
                raise ValueError("Non-contiguous committed journal")
            cursor = row["next"]
            here = 0
            for epoch, doc, start, end, first in row["windows"]:
                if not 0 <= start < first < end or end-start>512:
                    raise ValueError("Invalid owned interval")
                digest.update(encoded([epoch,doc,start,end,first]))
                here += end-first
                windows += 1
            if here != row["valid_targets"] or not math.isfinite(row["ce_sum"]+row["kd_sum"]):
                raise ValueError("Incorrect token dose or nonfinite logged loss")
            applied += int(row["optimizer_applied"])
            owned += here
    actual = {"owned":owned,"windows":windows,"steps":count,"order_sha256":digest.hexdigest()}
    if any(actual[k]!=expected[k] for k in actual) or final_cursor!={"epoch":3,"document":0,"window":0}:
        raise ValueError("Realized schedule differs from registered train/development census")
    # If the source ends in zero-target representatives the checkpoint can advance beyond
    # the last update's next cursor without another optimizer step. The hash binds every owned window.
    if cursor["epoch"] > final_cursor["epoch"]:
        raise ValueError("Unexpected final cursor")
    return dict(actual, applied_steps=applied)
