import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_git_evidence import byte_match


class SignedEvidenceBytesTest(unittest.TestCase):
    def test_only_exact_or_reversibly_packed_text_matches(self):
        lines = b"one\ntwo\n"
        packed = b"one\r\ntwo\r\n"
        expected = hashlib.sha256(packed).hexdigest()
        self.assertEqual(byte_match(packed, expected), "git_blob")
        self.assertEqual(byte_match(lines, expected), "crlf_checkout")
        self.assertEqual(byte_match(packed, hashlib.sha256(lines).hexdigest()), "lf_checkout")
        for changed in (b"one\ntwo\r\n", b"one\nTwo\n", b"\xff\n", b"one\0\ntwo\n"):
            self.assertEqual(byte_match(changed, expected), "mismatch")
