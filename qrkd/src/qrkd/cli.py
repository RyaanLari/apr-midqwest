"""Small research utilities; agent scheduling belongs to native Codex.

This module never calls an LLM, starts paid compute, or claims to enforce an
account-wide token budget. Scientific acceptance still requires independent
review against the frozen protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
TASK_STATES = {"ready", "waiting", "running", "review", "accepted", "blocked", "failed", "superseded"}
QUESTION_STATES = {"open", "supported", "negative", "inconclusive", "blocked"}
CLOSED_QUESTIONS = {"supported", "negative", "inconclusive"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path, default=None):
    if not path.exists() and default is not None:
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info(root: Path) -> dict:
    def call(*args):
        try:
            result = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                    text=True, timeout=15, check=False)
            return result.stdout.strip() if result.returncode == 0 else None
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
    commit = call("rev-parse", "HEAD")
    dirty = call("status", "--porcelain") if commit else None
    return {"commit": commit, "dirty": bool(dirty) if dirty is not None else None,
            "branch": call("branch", "--show-current") if commit else None}


def load_catalogues(root: Path) -> tuple[list[dict], list[dict]]:
    questions = read_json(root / "research/questions.json")["questions"]
    tasks = read_json(root / "research/tasks.json")["tasks"]
    return questions, tasks


def validate_catalogues(questions: list[dict], tasks: list[dict]) -> list[str]:
    errors = []
    qids = [q.get("id") for q in questions]
    tids = [t.get("id") for t in tasks]
    for name, ids in (("question", qids), ("task", tids)):
        if any(not isinstance(x, str) or not x for x in ids):
            errors.append(f"Missing or invalid {name} ID")
        if len(set(ids)) != len(ids):
            errors.append(f"Duplicate {name} IDs")
    by_id = {t.get("id"): t for t in tasks}
    for task in tasks:
        tid = task.get("id", "<missing>")
        for field in ("title", "question_ids", "workstream", "depends_on", "deliverables", "acceptance", "resources", "status"):
            if field not in task:
                errors.append(f"{tid}: missing {field}")
        for qid in task.get("question_ids", []):
            if qid not in qids:
                errors.append(f"{tid}: unknown question {qid}")
        for dep in task.get("depends_on", []):
            if dep not in by_id:
                errors.append(f"{tid}: unknown dependency {dep}")
        if task.get("status") not in TASK_STATES:
            errors.append(f"{tid}: invalid initial status")
    visiting, visited = set(), set()
    def visit(tid):
        if tid in visiting:
            errors.append(f"Dependency cycle through {tid}")
            return
        if tid in visited or tid not in by_id:
            return
        visiting.add(tid)
        for dep in by_id[tid].get("depends_on", []):
            visit(dep)
        visiting.remove(tid)
        visited.add(tid)
    for tid in by_id:
        visit(tid)
    return errors


def campaign_state(root: Path) -> dict:
    return read_json(root / "state/campaign.json", {"tasks": {}, "questions": {}})


def task_status(task: dict, state: dict) -> str:
    updates = state.get("tasks", {})
    explicit = updates.get(task["id"], {}).get("status")
    if explicit and explicit not in {"ready", "waiting"}:
        return explicit
    if all(updates.get(dep, {}).get("status") == "accepted" for dep in task.get("depends_on", [])):
        return "ready"
    return "waiting"


def snapshot(root: Path) -> dict:
    questions, tasks = load_catalogues(root)
    state = campaign_state(root)
    qrows = [{"id": q["id"], "title": q.get("title", q.get("question", "")),
              "status": state.get("questions", {}).get(q["id"], {}).get("status", "open")}
             for q in questions]
    trows = [{"id": t["id"], "title": t["title"], "workstream": t["workstream"],
              "status": task_status(t, state)} for t in tasks]
    qcounts = dict(Counter(q["status"] for q in qrows))
    return {"generated_at": utc_now(), "scope_id": state.get("scope_id", "qrkd-core-v1"),
            "campaign_status": state.get("status", "not_started"),
            "question_counts": qcounts, "task_counts": dict(Counter(t["status"] for t in trows)),
            "questions_closed": sum(qcounts.get(k, 0) for k in CLOSED_QUESTIONS),
            "questions_total": len(questions), "tasks": trows, "questions": qrows,
            "budget": read_json(root / "state/budget.json", {"usage_complete": False}),
            "git": git_info(root),
            "scope_note": "Blocked questions are not answered; starter smoke checks are not QRKD training results."}


def render_status(root: Path, output_dir: Path | None = None) -> dict:
    result = snapshot(root)
    requested = result["budget"].get("native_goal_allowance_tokens", "unknown")
    effective = result["budget"].get("native_goal_effective_allowance_tokens")
    coverage = result["budget"].get("native_goal_includes_descendants")
    report_dir = output_dir or root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "status.json", result)
    rows = ["# QRKD campaign status", "", f"Generated: {result['generated_at']}", "",
            f"Campaign: **{result['campaign_status']}**", "",
            f"Questions with reviewed terminal records: {result['questions_closed']} / {result['questions_total']}", "",
            "Blocked questions do not count as answered. Counts reflect recorded states, not independent validation by this utility.", "",
            "## Resource accounting", "",
            f"Requested native Goal allowance: {requested} tokens. Observed effective allowance: {effective if effective is not None else 'unknown'}.", "",
            f"Native counter includes descendants: {coverage if coverage is not None else 'unverified'}.", "",
            f"Usage complete: {result['budget'].get('usage_complete', False)}", "",
            "## Tasks", "", "| ID | Workstream | Status | Question / task |", "|---|---|---|---|"]
    for task in result["tasks"]:
        title = task["title"].replace("|", "\\|").replace("\n", " ")
        rows.append(f"| {task['id']} | {task['workstream']} | {task['status']} | {title} |")
    rows += ["", "## Reading this report", "",
             "The reporter's LATEST.md and dated reports explain accepted evidence. This file is a deterministic status view.",
             "No experimental advantage is established by the starter package.", ""]
    (report_dir / "STATUS.md").write_text("\n".join(rows), encoding="utf-8")
    return result


def evidence_exists(root: Path, reference: str) -> bool:
    path = Path(reference)
    return (path if path.is_absolute() else root / path).is_file()


def validate_review(root: Path, reference: str, kind: str, ident: str,
                    status: str, evidence: list[str]) -> dict:
    """Check review provenance structure, not whether its science is correct."""
    def resolve(value: str) -> Path:
        path = Path(value)
        return (path if path.is_absolute() else root / path).resolve()
    path = resolve(reference)
    if not path.is_file():
        raise ValueError("The independent review must be an existing JSON artifact, not just an ID.")
    record = read_json(path)
    if not isinstance(record, dict) or record.get("is_template"):
        raise ValueError("An actual structured review record is required.")
    if record.get("target") != {"kind": kind, "id": ident}:
        raise ValueError("Review target does not match this task/question.")
    if record.get("decision") != "accept" or record.get("recommended_status") != status:
        raise ValueError("Review must accept the exact requested outcome.")
    for key in ("review_id", "producer_id", "reviewer_id", "scope"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Review requires a nonempty {key}.")
    if record["producer_id"] == record["reviewer_id"]:
        raise ValueError("Producer and independent reviewer IDs must differ.")
    checks = record.get("checks_performed")
    if not isinstance(checks, list) or not checks or not all(isinstance(c, str) and c.strip() for c in checks):
        raise ValueError("Review must state checks actually performed.")
    records = record.get("evidence")
    if not isinstance(records, list) or not records:
        raise ValueError("Review must identify hashed evidence files.")
    reviewed_paths = set()
    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not isinstance(item.get("sha256"), str):
            raise ValueError("Each reviewed evidence item requires path and sha256.")
        evidence_path = resolve(item["path"])
        if not evidence_path.is_file() or sha256(evidence_path) != item["sha256"]:
            raise ValueError(f"Reviewed evidence is missing or changed: {item['path']}")
        reviewed_paths.add(evidence_path)
    if not {resolve(item) for item in evidence}.issubset(reviewed_paths):
        raise ValueError("Every acceptance evidence file must be covered by the review hashes.")
    return {"path": reference, "sha256": sha256(path), "review_id": record["review_id"],
            "reviewer_id": record["reviewer_id"], "producer_id": record["producer_id"]}


def verify_active_reviews(root: Path) -> dict:
    """Recheck active review receipts and all their evidence in this checkout."""
    state = campaign_state(root)
    verified, errors = [], {}
    for kind, terminal in (("task", {"accepted"}), ("question", {"supported", "negative", "inconclusive"})):
        for ident, row in state.get(kind + "s", {}).items():
            if row["status"] not in terminal:
                continue
            try:
                saved = row["reviewer_record"]
                actual = validate_review(root, saved["path"], kind, ident, row["status"], row["evidence"])
                if actual != saved:
                    raise ValueError("Review receipt differs from the accepted state record")
            except (KeyError, TypeError, ValueError, OSError) as exc:
                errors[ident] = str(exc)
            else:
                verified.append(ident)
    return {"passed": not errors, "verified_count": len(verified), "verified": verified, "errors": errors}


def update_record(root: Path, kind: str, ident: str, status: str, evidence: list[str],
                  note: str, reviewer: str | None = None) -> None:
    questions, tasks = load_catalogues(root)
    items = tasks if kind == "task" else questions
    if ident not in {item["id"] for item in items}:
        raise ValueError(f"Unknown {kind}: {ident}")
    valid_states = TASK_STATES if kind == "task" else QUESTION_STATES
    if status not in valid_states:
        raise ValueError(f"Invalid {kind} status: {status}")
    state = campaign_state(root)
    if kind == "task" and status in {"running", "review", "accepted"}:
        task = next(t for t in tasks if t["id"] == ident)
        missing = [dep for dep in task.get("depends_on", [])
                   if state.get("tasks", {}).get(dep, {}).get("status") != "accepted"]
        if missing:
            raise ValueError("Task prerequisites are not accepted: " + ", ".join(missing))
    if kind == "task" and state.get("tasks", {}).get(ident, {}).get("status") == "accepted" and status != "accepted":
        dependents = [t["id"] for t in tasks if ident in t.get("depends_on", [])
                      and state.get("tasks", {}).get(t["id"], {}).get("status") == "accepted"]
        if dependents:
            raise ValueError("Reopen accepted dependent tasks first: " + ", ".join(dependents))
    terminal = (kind == "task" and status == "accepted") or (kind == "question" and status in CLOSED_QUESTIONS)
    review_record = None
    if terminal:
        if not evidence or not all(evidence_exists(root, item) for item in evidence):
            raise ValueError("Acceptance/closure requires existing evidence files; a narrative assertion is insufficient.")
        if not reviewer:
            raise ValueError("Acceptance/closure requires the independent review JSON path.")
        review_record = validate_review(root, reviewer, kind, ident, status, evidence)
        if kind == "question" and not any(ident in task.get("question_ids", [])
                and state.get("tasks", {}).get(task["id"], {}).get("status") == "accepted" for task in tasks):
            raise ValueError("Question closure requires at least one accepted task covering this question.")
    if status in {"blocked", "failed", "inconclusive", "superseded"} and not note.strip():
        raise ValueError("This status requires a scoped explanatory note.")
    key = "tasks" if kind == "task" else "questions"
    stamp = utc_now()
    previous = state.setdefault(key, {}).get(ident)
    record = {"status": status, "evidence": evidence, "note": note,
              "reviewer_record": review_record, "updated_at": stamp}
    state.setdefault("history", []).append({"kind": kind, "id": ident,
                                            "previous": previous, "record": record})
    state[key][ident] = record
    state["updated_at"] = stamp
    if state.get("status", "not_started") == "not_started":
        state["status"] = "active"
    write_json(root / "state/campaign.json", state)


def doctor(root: Path) -> dict:
    version = None
    binary = shutil.which("codex")
    if binary:
        try:
            version = subprocess.run([binary, "--version"], capture_output=True, text=True,
                                     check=False, timeout=15).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            version = "unavailable"
    return {"python": sys.version.split()[0], "python_supported": sys.version_info >= (3, 10),
            "platform": platform.platform(), "git_available": shutil.which("git") is not None,
            "codex_binary": binary, "codex_version": version, "git": git_info(root),
            "native_subagents_verified": False, "native_goal_verified": False,
            "models_verified": False, "aggregate_token_scope_verified": False,
            "note": "Inventory only. The coordinator must verify native capabilities in its live session; no model calls made."}


def run_smoke_manifest(root: Path, output: Path | None = None) -> dict:
    from .smoke import run_smoke
    run_id = "smoke-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    out = output or root / "artifacts" / run_id
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory; existing results are never overwritten.")
    config = root / "configs/experiments/smoke.json"
    started = utc_now()
    result = run_smoke(out, config_path=config)
    evidence = {"schema_version": "1.0", "run_id": run_id, "kind": "starter_numerical_smoke",
                "scope": "Elementary circuit checks only; no full QRKD training, MPS benchmark, or advantage result.",
                "started_at": started, "completed_at": utc_now(), "code": git_info(root),
                "config_path": str(config.relative_to(root)), "config_sha256": sha256(config),
                "python": sys.version, "hardware": platform.platform(), "passed": result["passed"],
                "result_path": str((out / "smoke_results.json").resolve()),
                "result_sha256": sha256(out / "smoke_results.json"), "summary": result["summary"]}
    write_json(out / "manifest.json", evidence)
    return evidence


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    sub.add_parser("validate")
    sub.add_parser("verify-reviews", help="Rehash accepted review records and their cited evidence")
    sub.add_parser("status")
    tasks = sub.add_parser("tasks")
    tasks.add_argument("--role")
    tasks.add_argument("--ready", action="store_true")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--output", type=Path)
    report = sub.add_parser("render-status")
    report.add_argument("--output-dir", type=Path)
    for name in ("task-update", "question-update"):
        command = sub.add_parser(name)
        command.add_argument("id")
        command.add_argument("--status", required=True)
        command.add_argument("--evidence", action="append", default=[])
        command.add_argument("--note", default="")
        command.add_argument("--reviewer", help="Path to an independent structured review JSON artifact")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if args.command == "doctor":
            result = doctor(root)
        elif args.command == "validate":
            questions, task_rows = load_catalogues(root)
            errors = validate_catalogues(questions, task_rows)
            result = {"passed": not errors, "question_count": len(questions), "task_count": len(task_rows), "errors": errors}
        elif args.command == "verify-reviews":
            result = verify_active_reviews(root)
        elif args.command == "status":
            result = snapshot(root)
        elif args.command == "tasks":
            _, task_rows = load_catalogues(root)
            state = campaign_state(root)
            result = [dict(t, effective_status=task_status(t, state)) for t in task_rows
                      if (not args.role or t["workstream"] == args.role)
                      and (not args.ready or task_status(t, state) == "ready")]
        elif args.command == "smoke":
            result = run_smoke_manifest(root, args.output)
        elif args.command == "render-status":
            result = render_status(root, args.output_dir)
        else:
            update_record(root, "task" if args.command.startswith("task") else "question",
                          args.id, args.status, args.evidence, args.note, args.reviewer)
            result = {"updated": args.id, "status": args.status}
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 1 if isinstance(result, dict) and result.get("passed") is False else 0
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
