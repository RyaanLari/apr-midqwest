"""Disposable pilot resource ledger, charged across cooperative pauses and crashes."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import uuid


def append(path, row):
    with path.open("a", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def records(path):
    if not path.exists():
        return []
    return [json.loads(row) for row in path.read_text(encoding="utf8").splitlines() if row]


@contextmanager
def lock(path):
    # OS-held lease. A crash releases it without deleting the stable pathname.
    with Path(path).open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def utc_now():
    return datetime.now(timezone.utc)


def take_stock(rows):
    launches = {}
    resolved = {}
    updates = 0
    raw_eval_attempts = 0
    for row in rows:
        action, ident = row["event"], row["segment"]
        if action == "launch":
            if ident in launches:
                raise ValueError("Repeated launch identity in a bound budget ledger.")
            launches[ident] = row
        elif ident not in launches or ident in resolved:
            raise ValueError("Budget event is outside a live segment.")
        elif action == "update_attempt":
            if row["global_attempt"] != updates + 1:
                raise ValueError("The charged update sequence has a gap or duplicate.")
            updates += 1
        elif action == "evaluation_attempt":
            if row["owned_targets"] <= 0:
                raise ValueError("Invalid evaluation charge.")
            raw_eval_attempts += row["owned_targets"]
        elif action in ("exit", "unclosed_segment_charge"):
            elapsed = float(row["elapsed_seconds"])
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid charged segment elapsed wall.")
            resolved[ident] = elapsed
        else:
            raise ValueError(f"Unknown budget event {action}")
    open_segments = [launch for key, launch in launches.items() if key not in resolved]
    if len(open_segments)>1:
        raise ValueError("More than one unclosed device segment.")
    return math.fsum(resolved.values()), updates, raw_eval_attempts, open_segments


class Paused(RuntimeError):
    """The runner requested a cooperative, charged checkpoint pause."""


class Budget:
    def __init__(self, path, gate_sha, limits, segment_minutes, stop_path):
        self.path, self.gate_sha, self.limits, self.stop_path = path, gate_sha, limits, stop_path
        self.start_clock = time.monotonic()
        now = utc_now()
        rows = records(path)
        if any(row["gate_sha256"] != gate_sha for row in rows):
            raise ValueError("Budget history binds a different approval gate.")
        self.prior, self.attempts, self.eval_attempted, open_segments = take_stock(rows)
        for launch in open_segments:
            started = datetime.fromisoformat(launch["utc"])
            elapsed = (now-started).total_seconds()
            if elapsed < 0:
                raise ValueError("Wall clock moved backward over an unclosed segment.")
            self.prior += elapsed
            append(path, {"event":"unclosed_segment_charge", "segment":launch["segment"], "gate_sha256":gate_sha,
                          "utc":now.isoformat(),"elapsed_seconds":elapsed,
                          "note":"Conservative wall since last durable launch, including any unknown downtime."})
        self.available = min(limits["max_utility_wall_s"] - self.prior, segment_minutes * 60)
        self.segment = uuid.uuid4().hex
        self.open = False
        if self.available <= limits["reserve_drain_s"]:
            raise Paused("Remaining granted wall cannot cover the checkpoint drain reserve.")
        self.event("launch", pid=os.getpid(), prior_charged_wall_s=self.prior,
                   available_s=self.available, update_cap=limits["max_utility_updates"],
                   evaluation_target_cap=limits["max_evaluation_targets"])
        self.open = True

    def event(self, action, **extra):
        append(self.path, {"event":action, "segment":self.segment, "gate_sha256":self.gate_sha,
                          "utc":utc_now().isoformat(), **extra})

    def elapsed(self):
        return time.monotonic() - self.start_clock

    def guard(self):
        if (self.stop_path and self.stop_path.exists()) or self.elapsed() >= self.available - self.limits["reserve_drain_s"]:
            raise Paused("Checkpoint drain reserve, wall boundary, or cooperative stop reached.")

    def update(self, arm, step, owned):
        self.guard()
        if self.attempts >= self.limits["max_utility_updates"]:
            raise Paused("Granted cumulative attempted-update cap reached.")
        self.attempts += 1
        self.event("update_attempt", arm=arm, logical_step=step, expected_owned_targets=owned,
                   global_attempt=self.attempts)
        return self.attempts

    def evaluate(self, arm, step, target_count, doc_id):
        self.guard()
        if self.eval_attempted + target_count > self.limits["max_evaluation_targets"]:
            raise Paused("Granted cumulative evaluation ownership cap reached.")
        self.eval_attempted += target_count
        self.event("evaluation_attempt", arm=arm, logical_step=step, owned_targets=target_count, doc_id=doc_id)

    def close(self, status):
        if self.open:
            self.event("exit", status=status, elapsed_seconds=self.elapsed(), total_charged_s=self.prior+self.elapsed(),
                       attempted_updates=self.attempts, evaluation_target_reserve=self.eval_attempted,
                       exceeded_allocation=self.prior+self.elapsed() > self.limits["max_utility_wall_s"])
            self.open = False
