"""Focused checks for manifest verification and child lifecycle."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

from qrkd import instrumentation
from qrkd.cli import sha256, write_json
from qrkd.instrumentation import run_child, verify


class InstrumentationTests(unittest.TestCase):
    def test_primary_and_replay_agree_on_crlf_protocol_fingerprint(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            protocol = directory / "protocol.json"
            protocol.write_bytes(b'{\r\n  "schema_version": "fixture"\r\n}\r\n')
            config = root / instrumentation.CONFIG
            with patch.object(instrumentation, "PROTOCOL", str(protocol)), patch.object(
                instrumentation, "environment", return_value={}
            ):
                primary_path, primary = instrumentation.run(root, config, directory / "primary", 30)
                _, replay = instrumentation.run(root, config, directory / "replay", 30, replay_from=primary_path)
            self.assertEqual(primary["execution"]["status"], "succeeded")
            self.assertEqual(replay["execution"]["status"], "succeeded")
            self.assertTrue(replay["replay"]["numerical_result_sha256_matches"])

    def test_hash_verification_checks_the_retained_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            hashes = {}
            for name in (
                "environment.json", "resolved_config.json", "stdout.log", "stderr.log",
                "smoke_results.json", "child_resources.json",
            ):
                path = directory / name
                path.write_bytes(b"retained bytes")
                hashes[name] = sha256(path)
            write_json(directory / "manifest.json", {
                "execution": {"status": "succeeded"},
                "input_config": {"sha256": hashes["resolved_config.json"]},
                "artifact_sha256": hashes,
            })
            self.assertEqual(verify(directory)["artifact_sha256"], hashes)
            (directory / "stdout.log").write_bytes(b"changed bytes")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch: stdout.log"):
                verify(directory)

    def test_timeout_reaps_the_child_and_keeps_logs(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            command = [sys.executable, "-c", "import time; time.sleep(10)"]
            result = run_child(command, directory, directory, timeout=0.1)
            self.assertEqual(result["status"], "timed_out")
            self.assertGreater(result["pid"], 0)
            self.assertIsInstance(result["child_exit_code"], int)
            self.assertNotEqual(result["child_exit_code"], 0)
            self.assertTrue((directory / "stdout.log").is_file())
            self.assertTrue((directory / "stderr.log").is_file())

    def test_launch_failure_keeps_logs_without_inventing_exit_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result = run_child([str(directory / "missing-executable")], directory, directory, timeout=1)
            self.assertEqual(result["status"], "launch_failed")
            self.assertIsNone(result["pid"])
            self.assertIsNone(result["child_exit_code"])
            self.assertTrue(result["launch_error"])
            self.assertTrue((directory / "stdout.log").is_file())
            self.assertTrue((directory / "stderr.log").is_file())

    @unittest.skipUnless(os.name == "nt", "Exercises the Windows process tree")
    def test_windows_timeout_closes_descendant_log_handles(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            grandchild = "import os,time;print(os.getpid(),flush=True);time.sleep(30)"
            parent = (
                "import subprocess,sys;"
                f"subprocess.run([sys.executable,'-c',{grandchild!r}],check=True)"
            )
            outcome = run_child([sys.executable, "-c", parent], directory, directory, timeout=4)
            self.assertEqual(outcome["status"], "timed_out")
            self.assertEqual(outcome["termination"]["method"], "TerminateJobObject")
            self.assertEqual(outcome["termination"]["remaining_processes"], 0)
            self.assertGreaterEqual(outcome["termination"]["total_processes"], 2)
            self.assertGreater(int((directory / "stdout.log").read_text().strip()), 0)
            # Windows denies this rename while a descendant still has the log open.
            (directory / "stderr.log").rename(directory / "closed-stderr.log")
