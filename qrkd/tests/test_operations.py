"""Operational checks use temporary local files/Git only; no model calls."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path


def _load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


setup = _load_script("setup_worktrees")
viewer = _load_script("watch_reports")


@unittest.skipUnless(shutil.which("git"), "Git is required for worktree tests")
class WorktreeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "starter"
        self.root.mkdir()
        (self.root / "README.md").write_text("# Starter\n", encoding="utf-8")
        (self.root / ".gitignore").write_text("ignored/\n__pycache__/\n", encoding="utf-8")
        (self.root / "ignored").mkdir()
        (self.root / "ignored" / "output.json").write_text("{}", encoding="utf-8")
        (self.root / "__pycache__").mkdir()
        (self.root / "__pycache__" / "junk.pyc").write_bytes(b"cache")
        # Isolate identity checks from the developer's own Git configuration.
        config = self.base / "empty.gitconfig"
        config.write_text("", encoding="utf-8")
        # Restoring the entire environment can erase inherited empty Git
        # config values on Windows. Restore only the two keys this test owns.
        for key, value in {
            "GIT_CONFIG_GLOBAL": str(config), "GIT_CONFIG_NOSYSTEM": "1",
        }.items():
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__, key, os.environ[key])
            else:
                self.addCleanup(os.environ.pop, key, None)
            os.environ[key] = value

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], text=True, capture_output=True, check=True).stdout

    def test_initializes_all_roles_and_reuses_without_touching_coordinator_edits(self):
        first = setup.setup_worktrees(self.root, init_git=True)
        self.assertTrue(first["initialized"])
        self.assertEqual(set(first["worktrees"]), set(setup.ROLES))
        for role, record in first["worktrees"].items():
            self.assertEqual(record["branch"], f"agents/{role}")
            self.assertTrue((Path(record["path"]) / ".git").is_file())
            self.assertFalse(record["reused"])
            self.assertEqual(record["head_commit"], first["base_commit"])
        tracked = self.git("ls-files").splitlines()
        self.assertEqual(set(tracked), {".gitignore", "README.md"})
        self.assertEqual(self.git("log", "-1", "--format=%an <%ae>").strip(), "QRKD Research Agent <qrkd-agent@localhost>")
        self.assertNotIn("[user]", (self.root / ".git" / "config").read_text())
        (self.root / "README.md").write_text("coordinator edits\n", encoding="utf-8")
        before = self.git("status", "--porcelain")
        second = setup.setup_worktrees(self.root, init_git=True)
        self.assertFalse(second["initialized"])
        self.assertTrue(all(record["reused"] for record in second["worktrees"].values()))
        self.assertEqual(before, self.git("status", "--porcelain"))
        self.assertEqual(first["base_commit"], second["base_commit"])

    def test_inspection_finds_relocated_role_and_preserves_uncommitted_work(self):
        manifest = setup.setup_worktrees(self.root, init_git=True)
        original = Path(manifest["worktrees"]["reporter"]["path"])
        destination = self.base / "managed-reporter"
        self.git("worktree", "move", str(original), str(destination))
        (destination / "draft.md").write_text("in progress", encoding="utf-8")
        result = setup.inspect_registered(self.root)
        self.assertEqual(result["worktrees"]["reporter"]["path"], str(destination.resolve()))
        self.assertTrue(result["worktrees"]["reporter"]["dirty"])
        self.assertEqual((destination / "draft.md").read_text(), "in progress")

    def test_reused_clean_worker_reports_its_advanced_head(self):
        first = setup.setup_worktrees(self.root, init_git=True)
        worker = Path(first["worktrees"]["reporter"]["path"])
        (worker / "README.md").write_text("Reporter branch result\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(worker), "add", "README.md"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(worker), "-c", "user.name=Test Researcher",
             "-c", "user.email=test@localhost", "commit", "-m", "Advance reporter branch"],
            check=True, capture_output=True,
        )
        actual_head = subprocess.run(
            ["git", "-C", str(worker), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        second = setup.setup_worktrees(self.root)
        record = second["worktrees"]["reporter"]
        self.assertTrue(record["reused"])
        self.assertEqual(record["head_commit"], actual_head)
        self.assertNotEqual(record["head_commit"], second["base_commit"])
        self.assertEqual(second["base_commit"], first["base_commit"])
        self.assertEqual((worker / "README.md").read_text(), "Reporter branch result\n")

    def test_requires_opt_in_to_initialize(self):
        with self.assertRaisesRegex(setup.SetupError, "--init-git"):
            setup.setup_worktrees(self.root)
        self.assertFalse((self.root / ".git").exists())

    def test_initial_commit_ignores_existing_smoke_artifacts_and_caches(self):
        (self.root / ".gitignore").write_text(
            "ignored/\nartifacts/\n__pycache__/\n.pytest_cache/\n*.pyc\n", encoding="utf-8",
        )
        artifacts = self.root / "artifacts" / "smoke"
        artifacts.mkdir(parents=True)
        (artifacts / "metrics.json").write_text('{"passed": true}', encoding="utf-8")
        cache = self.root / ".pytest_cache"
        cache.mkdir()
        (cache / "lastfailed").write_text("{}", encoding="utf-8")
        result = setup.setup_worktrees(self.root, init_git=True)
        self.assertTrue(result["initialized"])
        self.assertEqual(set(self.git("ls-files").splitlines()), {".gitignore", "README.md"})
        self.assertTrue((artifacts / "metrics.json").exists())
        self.assertTrue((self.root / "__pycache__" / "junk.pyc").exists())
        self.assertTrue((cache / "lastfailed").exists())

    def test_refuses_unregistered_destination_without_overwriting(self):
        destination = self.base / "starter-worktrees" / "reporter"
        destination.mkdir(parents=True)
        sentinel = destination / "keep.txt"
        sentinel.write_text("preserve me", encoding="utf-8")
        with self.assertRaisesRegex(setup.SetupError, "unregistered"):
            setup.setup_worktrees(self.root, init_git=True)
        self.assertEqual(sentinel.read_text(), "preserve me")
        self.assertFalse((self.root / ".git").exists())

    def test_refuses_dirty_registered_worker(self):
        first = setup.setup_worktrees(self.root, init_git=True)
        worker = Path(first["worktrees"]["reporter"]["path"])
        (worker / "notes.txt").write_text("unfinished findings", encoding="utf-8")
        with self.assertRaisesRegex(setup.SetupError, "contains changes"):
            setup.setup_worktrees(self.root)
        self.assertEqual((worker / "notes.txt").read_text(), "unfinished findings")

    def test_git_file_is_recognized_and_never_reinitialized(self):
        first = setup.setup_worktrees(self.root, init_git=True)
        linked_root = Path(first["worktrees"]["reporter"]["path"])
        marker = (linked_root / ".git").read_text()
        with self.assertRaisesRegex(setup.SetupError, "already checked out"):
            setup.setup_worktrees(linked_root, init_git=True)
        self.assertEqual((linked_root / ".git").read_text(), marker)


class ReportSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "reports").mkdir()

    def test_empty_campaign_has_explicit_not_started_status(self):
        snapshot = viewer.get_report_snapshot(self.root)
        self.assertEqual(json.loads(snapshot["status_json"])["state"], "not_started")
        self.assertEqual(snapshot["report_source"], "")
        self.assertTrue(all(isinstance(value, str) for value in snapshot.values()))

    def test_latest_precedes_status_and_untrusted_markdown_stays_text(self):
        (self.root / "reports" / "status.json").write_text('{"completed": 2}', encoding="utf-8")
        (self.root / "reports" / "STATUS.md").write_text("fallback", encoding="utf-8")
        text = "# Result\n<script>never execute this</script>"
        (self.root / "reports" / "LATEST.md").write_text(text, encoding="utf-8")
        snapshot = viewer.get_report_snapshot(self.root)
        self.assertEqual(json.loads(snapshot["status_json"]), {"completed": 2})
        self.assertEqual(snapshot["report_markdown"], text)
        self.assertEqual(snapshot["report_source"], "reports/LATEST.md")
        (self.root / "reports" / "LATEST.md").unlink()
        self.assertEqual(viewer.get_report_snapshot(self.root)["report_markdown"], "fallback")

    def test_rejects_malformed_or_nonobject_status(self):
        path = self.root / "reports" / "status.json"
        for text in ("invalid", "[]", "null", '{"value": NaN}'):
            with self.subTest(text=text):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(viewer.SnapshotError):
                    viewer.get_report_snapshot(self.root)

    def test_rejects_symlink_to_unrelated_file(self):
        secret = self.root / "private.txt"
        secret.write_text("not a report", encoding="utf-8")
        try:
            (self.root / "reports" / "LATEST.md").symlink_to(secret)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                self.skipTest("This Windows process lacks permission to create symlinks.")
            raise
        with self.assertRaisesRegex(viewer.SnapshotError, "symlinks"):
            viewer.get_report_snapshot(self.root)

    def test_check_cli_prints_snapshot_without_server(self):
        result = subprocess.run(
            [sys.executable, str(Path(viewer.__file__)), "--root", str(self.root), "--check"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        self.assertEqual(json.loads(json.loads(result.stdout)["status_json"])["state"], "not_started")

    def test_http_serves_report_text_and_refuses_arbitrary_files(self):
        (self.root / "private.txt").write_text("private material", encoding="utf-8")
        (self.root / "reports" / "LATEST.md").write_text("<script>example</script>", encoding="utf-8")
        server = viewer.ThreadingHTTPServer(("127.0.0.1", 0), viewer.make_handler(self.root))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                connection.request("GET", "/api/report")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Content-Type"), "text/plain; charset=utf-8")
                self.assertEqual(response.read().decode(), "<script>example</script>")
                for path in ("/private.txt", "/../private.txt", "/reports/LATEST.md"):
                    connection.request("GET", path)
                    response = connection.getresponse()
                    self.assertEqual(response.status, 404)
                    self.assertNotIn("private material", response.read().decode())
            finally:
                connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

if __name__ == "__main__":
    unittest.main()
