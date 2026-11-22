from pathlib import Path
import json
import tempfile
import unittest

from qrkd.cli import validate_catalogues, update_record, task_status, write_json, sha256, render_status, verify_active_reviews


class CampaignTests(unittest.TestCase):
    def fixture(self):
        q = [{"id": "Q1", "title": "A question"}]
        t = [{"id": "T1", "title": "First", "question_ids": ["Q1"], "workstream": "reviewer",
              "depends_on": [], "deliverables": ["evidence"], "acceptance": ["review"],
              "resources": {"gpu": 0}, "status": "ready"},
             {"id": "T2", "title": "Second", "question_ids": ["Q1"], "workstream": "experiments",
              "depends_on": ["T1"], "deliverables": ["evidence"], "acceptance": ["review"],
              "resources": {"gpu": 0}, "status": "waiting"}]
        return q, t

    def initialize(self, root):
        q, t = self.fixture()
        write_json(root / "research/questions.json", {"questions": q})
        write_json(root / "research/tasks.json", {"tasks": t})
        write_json(root / "evidence.json", {"fixture_metric": 0.5})

    def make_review(self, root, kind="task", ident="T1", status="accepted"):
        name = f"review-{kind}-{ident}.json"
        write_json(root / name, {
            "review_id": f"R-{kind}-{ident}", "target": {"kind": kind, "id": ident},
            "decision": "accept", "recommended_status": status,
            "producer_id": "producer-fixture", "reviewer_id": "reviewer-fixture",
            "scope": "A fixture used only to test state validation.",
            "checks_performed": ["Fixture consistency check."],
            "evidence": [{"path": "evidence.json", "sha256": sha256(root / "evidence.json")}]
        })
        return name

    def accept_task(self, root, ident="T1"):
        review = self.make_review(root, ident=ident)
        update_record(root, "task", ident, "accepted", ["evidence.json"], "fixture", review)

    def test_rejects_cycles_and_unknown_references(self):
        q, t = self.fixture()
        self.assertEqual(validate_catalogues(q, t), [])
        t[0]["depends_on"] = ["T2"]
        self.assertTrue(any("cycle" in e for e in validate_catalogues(q, t)))
        t[0]["depends_on"] = ["missing"]
        self.assertTrue(any("unknown dependency" in e for e in validate_catalogues(q, t)))

    def test_dependency_acceptance_is_required(self):
        _, t = self.fixture()
        self.assertEqual(task_status(t[1], {"tasks": {}}), "waiting")
        self.assertEqual(task_status(t[1], {"tasks": {"T1": {"status": "review"}}}), "waiting")
        self.assertEqual(task_status(t[1], {"tasks": {"T1": {"status": "accepted"}}}), "ready")

    def test_terminal_record_requires_evidence_and_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            with self.assertRaises(ValueError):
                update_record(root, "question", "Q1", "supported", [], "", "R1")
            with self.assertRaises(ValueError):
                update_record(root, "question", "Q1", "supported", ["evidence.json"], "")
            with self.assertRaisesRegex(ValueError, "existing JSON"):
                update_record(root, "question", "Q1", "supported", ["evidence.json"], "scoped", "R1")
            self.accept_task(root)
            review = self.make_review(root, "question", "Q1", "supported")
            update_record(root, "question", "Q1", "supported", ["evidence.json"], "scoped", review)
            state = json.loads((root / "state/campaign.json").read_text())
            self.assertEqual(state["questions"]["Q1"]["status"], "supported")
            self.assertEqual(state["questions"]["Q1"]["reviewer_record"]["review_id"], "R-question-Q1")

    def test_blocker_must_be_explained(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            q, t = self.fixture()
            write_json(root / "research/questions.json", {"questions": q})
            write_json(root / "research/tasks.json", {"tasks": t})
            with self.assertRaises(ValueError):
                update_record(root, "task", "T1", "blocked", [], "")

    def test_transition_cannot_bypass_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            review = self.make_review(root, ident="T2")
            for status in ("running", "review", "accepted"):
                with self.subTest(status=status), self.assertRaisesRegex(ValueError, "prerequisites"):
                    update_record(root, "task", "T2", status, ["evidence.json"], "", review)
            self.accept_task(root)
            update_record(root, "task", "T2", "running", [], "")

    def test_self_review_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            review = self.make_review(root)
            record = json.loads((root / review).read_text())
            record["reviewer_id"] = record["producer_id"]
            write_json(root / review, record)
            with self.assertRaisesRegex(ValueError, "must differ"):
                update_record(root, "task", "T1", "accepted", ["evidence.json"], "", review)

    def test_review_target_and_outcome_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            for field, value in (("target", {"kind": "task", "id": "T2"}),
                                 ("recommended_status", "negative"), ("decision", "reject"),
                                 ("checks_performed", []), ("is_template", True)):
                review = self.make_review(root)
                record = json.loads((root / review).read_text())
                record[field] = value
                write_json(root / review, record)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    update_record(root, "task", "T1", "accepted", ["evidence.json"], "", review)

    def test_changed_evidence_invalidates_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            review = self.make_review(root)
            write_json(root / "evidence.json", {"fixture_metric": 100})
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                update_record(root, "task", "T1", "accepted", ["evidence.json"], "", review)

    def test_unreviewed_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            review = self.make_review(root)
            write_json(root / "extra.json", {"extra": True})
            with self.assertRaisesRegex(ValueError, "covered by the review"):
                update_record(root, "task", "T1", "accepted", ["evidence.json", "extra.json"], "", review)

    def test_active_audit_detects_changed_review_and_raw_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            self.accept_task(root)
            self.assertEqual(verify_active_reviews(root)["verified"], ["T1"])
            path = root / "review-task-T1.json"
            before = path.read_bytes()
            review = json.loads(before)
            review["scope"] += " Changed after acceptance."
            write_json(path, review)
            self.assertIn("receipt differs", verify_active_reviews(root)["errors"]["T1"])
            path.write_bytes(before)
            write_json(root / "evidence.json", {"fixture_metric": -2})
            self.assertIn("missing or changed", verify_active_reviews(root)["errors"]["T1"])

    def test_transitions_preserve_prior_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            update_record(root, "task", "T1", "running", [], "first attempt")
            update_record(root, "task", "T1", "blocked", [], "source unavailable")
            state = json.loads((root / "state/campaign.json").read_text())
            self.assertEqual(state["tasks"]["T1"]["status"], "blocked")
            self.assertEqual(len(state["history"]), 2)
            self.assertEqual(state["history"][1]["previous"]["note"], "first attempt")
            self.assertEqual(state["history"][0]["record"]["status"], "running")

    def test_reopen_dependents_before_prerequisite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            self.accept_task(root, "T1")
            self.accept_task(root, "T2")
            with self.assertRaisesRegex(ValueError, "dependent tasks first"):
                update_record(root, "task", "T1", "blocked", [], "counterexample")
            update_record(root, "task", "T2", "blocked", [], "invalid prerequisite")
            update_record(root, "task", "T1", "blocked", [], "counterexample")

    def test_question_requires_accepted_covering_task(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            review = self.make_review(root, "question", "Q1", "supported")
            with self.assertRaisesRegex(ValueError, "accepted task covering"):
                update_record(root, "question", "Q1", "supported", ["evidence.json"], "", review)

    def test_report_reads_canonical_state_and_writes_reporter_location(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "coordinator"
            destination = Path(folder) / "reporter" / "reports"
            self.initialize(root)
            result = render_status(root, destination)
            self.assertEqual(result["questions_closed"], 0)
            self.assertTrue((destination / "status.json").is_file())
            self.assertFalse((root / "reports").exists())


if __name__ == "__main__":
    unittest.main()
