#!/usr/bin/env python3
"""Serve a read-only report viewer on loopback; no model calls or external assets."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

MAX_REPORT_BYTES = 2 * 1024 * 1024


class SnapshotError(ValueError):
    """A report is malformed, too large, or outside the fixed report paths."""


def _reject_nonfinite_json(value: str):
    raise SnapshotError(f"Non-finite JSON number {value} is not supported in status reports.")


def _read_report(root: Path, filename: str) -> str | None:
    reports = root / "reports"
    path = reports / filename
    if reports.is_symlink() or path.is_symlink():
        raise SnapshotError("Report paths must be regular files, not symlinks.")
    if not path.exists():
        return None
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise SnapshotError("Report path is not a regular file within the selected repository.")
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_REPORT_BYTES + 1)
        if len(data) > MAX_REPORT_BYTES:
            raise SnapshotError(f"{filename} exceeds the 2 MiB viewer limit.")
        return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except (OSError, UnicodeError) as error:
        raise SnapshotError(f"Cannot read {filename} as UTF-8 text.") from error


def get_report_snapshot(root: Path | str) -> dict[str, str]:
    """Read only fixed report files and return string-valued snapshot fields.

    `status_json` is a validated JSON object serialized as text.
    `report_markdown` is plain source text, never executable HTML.
    Missing reports represent a not-started campaign; malformed files are errors.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise SnapshotError("The selected repository root does not exist.")
    status_text = _read_report(root, "status.json")
    if status_text is None:
        status = {"state": "not_started", "message": "No status report has been written yet."}
    else:
        try:
            status = json.loads(status_text, parse_constant=_reject_nonfinite_json)
        except json.JSONDecodeError as error:
            raise SnapshotError("reports/status.json is not valid JSON.") from error
        if not isinstance(status, dict):
            raise SnapshotError("reports/status.json must contain a JSON object.")
    report_text = _read_report(root, "LATEST.md")
    report_source = "reports/LATEST.md"
    if report_text is None:
        report_text = _read_report(root, "STATUS.md")
        report_source = "reports/STATUS.md"
    if report_text is None:
        report_text = "No incremental report has been written yet."
        report_source = ""
    return {
        "status_json": json.dumps(status, ensure_ascii=False, indent=2),
        "report_markdown": report_text,
        "report_source": report_source,
    }


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>QRKD research reports</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;max-width:1120px;margin:40px auto;padding:0 24px;color:#172033;background:#f7f9fc}
h1{line-height:1.2}p{color:#42516b}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;border:1px solid #dae1ed;border-radius:10px;padding:22px}
#error{color:#9b2424}small{color:#54627a}
</style>
<h1>QRKD research reports</h1>
<p>Local read-only view. Refreshes every 15 seconds. Open the native reporter thread for discussion.</p>
<small id="updated">Loading reports...</small><p id="error" role="alert"></p>
<h2>Campaign status</h2><pre id="status"></pre>
<h2>Latest incremental report</h2><pre id="report"></pre>
<script>
async function refresh(){
 try{
  const responses=await Promise.all([fetch('/api/status',{cache:'no-store'}),fetch('/api/report',{cache:'no-store'})]);
  if(responses.some(r=>!r.ok))throw new Error('Reports are temporarily unavailable or invalid. Check the report files.');
  const status=await responses[0].json(); const report=await responses[1].text();
  document.getElementById('status').textContent=JSON.stringify(status,null,2);
  document.getElementById('report').textContent=report;
  document.getElementById('updated').textContent='Last read: '+new Date().toLocaleString();
  document.getElementById('error').textContent='';
 }catch(error){document.getElementById('error').textContent=error.message;}
}
refresh();setInterval(refresh,15000);
</script></html>
"""


def make_handler(root: Path):
    """Construct a handler with an explicit allowlist and no directory serving."""
    class ReportHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _reply(self, code: int, content: str, content_type: str, *, head: bool = False):
            payload = content.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            if not head:
                self.wfile.write(payload)

        def _serve(self, *, head: bool = False):
            port = self.server.server_port
            host = self.headers.get("Host", "").lower()
            if host not in {"127.0.0.1", "localhost", f"127.0.0.1:{port}", f"localhost:{port}"}:
                self._reply(403, "Local host required.\n", "text/plain; charset=utf-8", head=head)
                return
            path = urlsplit(self.path).path
            if path == "/":
                self._reply(200, PAGE, "text/html; charset=utf-8", head=head)
                return
            if path not in {"/api/status", "/api/report"}:
                self._reply(404, "Not found.\n", "text/plain; charset=utf-8", head=head)
                return
            try:
                snapshot = get_report_snapshot(root)
                if path == "/api/status":
                    self._reply(200, snapshot["status_json"], "application/json; charset=utf-8", head=head)
                else:
                    self._reply(200, snapshot["report_markdown"], "text/plain; charset=utf-8", head=head)
            except SnapshotError:
                self._reply(503, "Report files are unavailable or invalid.\n", "text/plain; charset=utf-8", head=head)

        def do_GET(self):
            self._serve()

        def do_HEAD(self):
            self._serve(head=True)

    return ReportHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check", action="store_true", help="Validate and print a report snapshot; do not start a server.")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    try:
        snapshot = get_report_snapshot(root)
        if args.check:
            print(json.dumps(snapshot, ensure_ascii=False, indent=2))
            return 0
        if not 1 <= args.port <= 65535:
            raise SnapshotError("Port must be between 1 and 65535.")
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(root))
        print(f"QRKD reports: http://127.0.0.1:{args.port} (Ctrl-C stops the viewer)", flush=True)
        try:
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    except (SnapshotError, OSError) as error:
        print(f"Report viewer stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
