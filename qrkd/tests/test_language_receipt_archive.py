import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from archive_language_receipts import build_archive


class LanguageReceiptArchiveTest(unittest.TestCase):
    def test_small_metadata_archive_binds_external_model_and_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            trial = source / "artifacts" / "trial-one"
            trial.mkdir(parents=True)
            model = trial / "student.latest.pt"
            model.write_bytes(b"immutable model")
            receipt = {"job_id": trial.name, "status": "complete", "runtime": {"source_commit": "a" * 40},
                       "checkpoint_sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
            raw = json.dumps(receipt).encode()
            (trial / "receipt.json").write_bytes(raw)
            with zipfile.ZipFile(io.BytesIO(build_archive(trial, source))) as bundle:
                self.assertEqual(set(bundle.namelist()), {"receipt.json", "archive-index.json"})
                self.assertEqual(bundle.read("receipt.json"), raw)
                index = json.loads(bundle.read("archive-index.json"))
                self.assertEqual(index["model"]["sha256"], receipt["checkpoint_sha256"])
                self.assertEqual(index["source_directory"], "artifacts/trial-one")
            model.write_bytes(b"changed model")
            with self.assertRaisesRegex(ValueError, "Checkpoint does not match"):
                build_archive(trial, source)
