"""Fetch an SRC-001 snapshot with Python stdlib, preserving response bytes and provenance."""
import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = "https://api.github.com/repos/merlinquantum/reproduced_papers"
SOURCES = {
    "S01.pdf": "https://arxiv.org/pdf/2508.13054v1",
    "S01.html": "https://arxiv.org/html/2508.13054v1",
    "S02.pdf": "https://openreview.net/pdf/bc5f6bd8a38eff58202267a3b25945d11244ef43.pdf",
    "S02-note.json": "https://api2.openreview.net/notes?id=SZZPszqRiU",
    "S02-edits.json": "https://api2.openreview.net/notes/edits?note.id=SZZPszqRiU",
    "S03.html": "https://proceedings.mlr.press/v322/liu26b.html",
    "S03.pdf": "https://raw.githubusercontent.com/mlresearch/v322/main/assets/liu26b/liu26b.pdf",
    "S04-commit.json": BASE + "/commits/main",
}

def fetch(output, name, url):
    started = time.monotonic()
    entry = {"name": name, "url": url, "accessed_utc": datetime.now(timezone.utc).isoformat()}
    request = urllib.request.Request(url, headers={"User-Agent": "QRKD-public-source-audit/1.0"})
    try:
        try:
            stream = urllib.request.urlopen(request, timeout=20)
        except urllib.error.HTTPError as exc:
            stream = exc
        with stream:
            data = stream.read()
            entry.update(status=stream.status, final_url=stream.geturl(), content_type=stream.headers.get("Content-Type"))
        valid = entry["status"] == 200
        if name.endswith(".pdf"):
            valid = valid and data.startswith(b"%PDF-")
        if name.endswith(".json"):
            valid = valid and data.lstrip().startswith((b"{", b"["))
        dest = output / (name if valid else name + ".response")
        dest.write_bytes(data)
        entry.update(accepted=valid, path=dest.name, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    except (OSError, ValueError) as exc:
        entry.update(accepted=False, error=repr(exc))
    entry["elapsed_seconds"] = round(time.monotonic() - started, 3)
    print(name, entry.get("status"), entry["accepted"], entry.get("error", ""), flush=True)
    return entry

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    output = parser.parse_args().directory
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / "retrieval.json"
    if ledger.exists():
        raise SystemExit("Existing snapshot. Supply a fresh output directory.")
    entries = [fetch(output, name, url) for name, url in SOURCES.items()]
    if (output / "S04-commit.json").exists():
        sha = json.loads((output / "S04-commit.json").read_bytes())["sha"]
        raw = "https://raw.githubusercontent.com/merlinquantum/reproduced_papers/" + sha + "/papers/QRKD/"
        for name, path in [("S04-README.md", "README.md"), ("S05-losses.py", "lib/losses.py")]:
            entries.append(fetch(output, name, raw + path))
    ledger.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
