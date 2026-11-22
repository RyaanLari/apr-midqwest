"""Compare a native Goal's counter with this campaign's eight local usage feeds."""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=90)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--codex-dir", type=Path, default=Path.home() / ".codex")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 120:
        parser.error("--seconds must be between 1 and 120")
    root = Path(__file__).resolve().parents[1]
    roster = json.loads((root / "state/agents.json").read_text(encoding="utf-8"))
    ids = {"coordinator": roster["coordinator"]["native_id"]}
    ids.update({role: rec["native_id"] for role, rec in roster["roles"].items()})
    database = args.codex_dir / "goals_1.sqlite"
    conn = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    streams = {}
    counters = {role: None for role in ids}
    rate = None
    observations = []
    try:
        for role, tid in ids.items():
            matches = list((args.codex_dir / "sessions").glob(f"*/*/*/*{tid}.jsonl"))
            if len(matches) == 1:
                streams[role] = matches[0].open("rb")
        finish = time.monotonic() + args.seconds
        while True:
            for role, stream in streams.items():
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        stream.seek(offset)
                        break
                    if b'"token_count"' not in line:
                        continue
                    event = json.loads(line)
                    payload = event.get("payload", {})
                    if event.get("type") != "event_msg" or payload.get("type") != "token_count":
                        continue
                    total = (payload.get("info") or {}).get("total_token_usage")
                    if total:
                        counters[role] = {k: total[k] for k in
                                          ("input_tokens", "cached_input_tokens", "output_tokens")}
                    if role == "coordinator" and payload.get("rate_limits"):
                        rate = (payload["rate_limits"].get("primary") or {}).copy()
            row = conn.execute(
                "SELECT tokens_used, token_budget, updated_at_ms FROM thread_goals WHERE thread_id=?",
                (ids["coordinator"],)).fetchone()
            if row is None:
                raise RuntimeError("The registered coordinator has no observable Goal row.")
            counts = {r: (u["input_tokens"] - u["cached_input_tokens"] + u["output_tokens"]
                          if u is not None else None) for r, u in counters.items()}
            record = {"goal_tokens": row[0], "goal_updated_ms": row[2], "per_thread": counts}
            if not observations or observations[-1]["value"] != record:
                observations.append({"read_time_utc": datetime.now(timezone.utc).isoformat(),
                                     "value": record})
            if time.monotonic() >= finish:
                break
            time.sleep(0.5)
    finally:
        for stream in streams.values():
            stream.close()
        conn.close()
    result = {"goal_thread": ids["coordinator"], "roster": ids, "budget": row[1],
              "duration_requested_s": args.seconds, "final_usage_feeds": counters,
              "primary_provider_window": rate,
              "method": "Read-only matching native Goal row and per-thread cumulative input minus cached input plus output. Read times can differ from accounting event times. Missing counters stay null.",
              "observations": observations}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(f"Recorded {len(observations)} distinct snapshots for {len(streams)} streams.")


if __name__ == "__main__":
    main()
