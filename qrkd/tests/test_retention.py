import json
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from retain_run import retain


class RetentionTests(unittest.TestCase):
    def test_closed_trial_can_be_retained_without_copying_an_active_sibling(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, worker = base / "integration", base / "worker"
            (root / "state").mkdir(parents=True)
            (root / "state/agents.json").write_text(json.dumps({"roles": {"experiments": {"worktree": str(worker)}}}))
            queue = worker / "artifacts/queue"
            (queue / "finished").mkdir(parents=True)
            (queue / "finished/metrics.json").write_text("{}")
            (queue / "active").mkdir()
            (queue / "active/progress").write_text("running")

            receipt = retain(root, "experiments", "finished", collection="queue")
            self.assertEqual(receipt["files_verified"], 1)
            record = json.loads(Path(receipt["record"]).read_text())
            self.assertEqual(record["canonical_directory"], "artifacts/queue/finished")
            self.assertFalse((root / "artifacts/queue/active").exists())
            self.assertEqual(retain(root, "experiments", "finished", collection="queue"), receipt)
            with self.assertRaisesRegex(ValueError, "registered elsewhere"):
                retain(root, "experiments", "finished", collection="other")
            with self.assertRaisesRegex(ValueError, "individual directory names"):
                retain(root, "experiments", "finished", collection="..")
