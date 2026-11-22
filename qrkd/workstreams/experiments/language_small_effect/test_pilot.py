"""CPU-only checks for pilot ownership, physical capacity and score escrow."""

from copy import deepcopy
import inspect
import json
from pathlib import Path
import subprocess
import unittest

from contract import EXECUTION, KD, L2, PAIRS, LIMITS, capacity, roster_pilot
from run_pilot import ROSTER, public_arm, verify_gate, sha

HERE = Path(__file__).resolve().parent
ROSTER_BLOB=("139f918c2803b6510c646f822b76e91fe64e1165:"
             "workstreams/tensor_networks/language_small_effect_roster/roster.json")


class PilotTests(unittest.TestCase):
    def test_capacity_stops_before_extra_application_or_skip(self):
        self.assertTrue(capacity(126,129,3))
        self.assertFalse(capacity(127,130,3))
        for args in ((126,130,4),(127,131,4),(2,5,2),(128,128,0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                capacity(*args)
        self.assertEqual(LIMITS["max_evaluation_targets"],1889280)
        self.assertEqual(LIMITS["max_utility_updates"],2096)

    def test_frozen_roster_has_no_legacy_or_confirmation_seeds(self):
        import hashlib
        raw=subprocess.check_output(["git","show",ROSTER_BLOB])
        self.assertEqual(hashlib.sha256(raw).hexdigest(),ROSTER)
        roster=json.loads(raw)
        rows=roster_pilot(roster)
        self.assertEqual(len(rows),PAIRS)
        self.assertEqual([row["arm_order"][0] for row in rows],[L2,KD,KD,L2,L2,KD,L2,KD])
        self.assertGreater(rows[1]["initialization_seed"],2**53)
        for mutate in (
            lambda r: r["pilot"][0].update(master_seed=209849),
            lambda r: r["pilot"][0].update(master_seed=r["confirmation"][0]["master_seed"]),
            lambda r: r["pilot"][0].update(dropout_seed=r["pilot"][1]["dropout_seed"]),
            lambda r: r["pilot"][0].update(arm_order=[KD,L2]),
        ):
            altered=deepcopy(roster)
            mutate(altered)
            with self.assertRaises(ValueError):
                roster_pilot(altered)

    def test_public_arm_is_allowlist_and_template_stays_inactive(self):
        # A dictionary with inert values permits checking the allowlist's output.
        class Dummy(dict):
            def __missing__(self,key):
                return "measurement of "+key
        report=Dummy(endpoint_nll=8.123, nll_sum=42, scores=[1], mean_difference=-.001,
                     articles=[{"mean_nll":7.890}], perplexity=3.2)
        public=public_arm(report)
        self.assertNotIn("scores",public)
        self.assertNotIn("perplexity",public)
        self.assertNotIn("articles",public)
        self.assertNotIn("mean_difference",public)
        self.assertNotIn("nll_sum",public)
        self.assertIn("endpoint_sha256",public)
        gate=HERE/"gate-template.json"
        self.assertEqual(json.loads(gate.read_bytes())["execution_id"],EXECUTION)
        from types import SimpleNamespace
        with self.assertRaisesRegex(ValueError,"positive"):
            verify_gate(SimpleNamespace(gate=gate,gate_sha256=sha(gate)),None,{})


if __name__=="__main__":
    unittest.main()
