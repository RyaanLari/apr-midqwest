"""Design/CPU source checks for the frozen 32-update truncation."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import unittest

from early_contract import (DOSE,EDGES,KD,L2,LIMITS,MAX_PHYSICAL_PER_ARM,TOKENS,WITNESS,
                            assert_roster,capacity,digest)
from run import ROSTER,TAPE_REFERENCE,frozen_sources

HERE=Path(__file__).resolve().parent
ROSTER_REF="3ee0cf04061b190ea0ac3c3866900f899a62944b:workstreams/tensor_networks/language_early32_roster/"
OLD_ROSTER="139f918c2803b6510c646f822b76e91fe64e1165:workstreams/tensor_networks/language_small_effect_roster/roster.json"
WITNESS_REF="1a6da8202b293373c2217439e9f437c4c02f0e92:workstreams/experiments/language_utility/analysis/training-witness.json"


def blob(ref):
    return subprocess.check_output(["git","show",ref])


class Boundaries(unittest.TestCase):
    def test_exact_fit_body_change_only_at_scoring_paths(self):
        fitdir=HERE.parent/"language_small_effect"
        _,train=frozen_sources(fitdir)
        baseline=(fitdir/"fit.py").read_text(encoding="utf8")
        dose32=(HERE/"fit32.py").read_text(encoding="utf8")
        pattern='def train_and_score('
        before=baseline[baseline.index(pattern):]
        after=dose32[dose32.index(pattern):]
        self.assertEqual(after,before.replace('"endpoint-0127.json"','f"endpoint-{DOSE:04d}.json"')
                        .replace('"dev-step-0127"','f"dev-step-{DOSE:04d}"'))
        self.assertEqual((train.__globals__["DOSE"],train.__globals__["TOKENS"],train.__globals__["EDGES"]),
                         (32,8365,128))

    def test_fixed_32_boundary_caps_verified_amp_and_partial(self):
        self.assertTrue(capacity(31,34,3))
        self.assertFalse(capacity(32,35,3))
        self.assertEqual(MAX_PHYSICAL_PER_ARM,35)
        self.assertEqual(LIMITS["max_utility_updates"],12*35)
        self.assertEqual(LIMITS["max_evaluation_targets"],1416960)
        for counts in ((31,35,4),(32,36,4),(33,33,0),(31,33,0),(30,32,4)):
            with self.subTest(counts=counts),self.assertRaises(ValueError):
                capacity(*counts)

    def test_true_enrollment_witness_and_reject_distorted_order(self):
        human=blob(ROSTER_REF+"roster.json")
        tape=blob(ROSTER_REF+"tape.json")
        self.assertEqual((sha256(human).hexdigest(),sha256(tape).hexdigest()),(ROSTER,TAPE_REFERENCE))
        fixed=json.loads(human)["rows"]
        old=json.loads(blob(OLD_ROSTER))
        self.assertEqual([r["master_seed"] for r in assert_roster(fixed,old)],
                         [1147509026,1052284897,1342834813,1282219695,629210664,765272615])
        self.assertEqual([r["arm_order"][0] for r in fixed],[KD,L2,KD,L2,KD,L2])
        self.assertEqual(fixed[1]["initialization_seed"],11112326688705750375)
        for forged in ({**fixed[0],"arm_order":[L2,KD]},
                       {**fixed[0],"master_seed":old["pilot"][0]["master_seed"]},
                       {**fixed[0],"dropout_seed":float(fixed[0]["dropout_seed"])}):
            with self.assertRaises(ValueError):
                assert_roster([forged,*fixed[1:]],old)
        steps=json.loads(blob(WITNESS_REF))["steps"][:DOSE]
        self.assertEqual(digest(steps),WITNESS)
        self.assertEqual(sum(x["owned_targets"] for x in steps),TOKENS)
        self.assertEqual(sum(x["pair_occurrences"] for x in steps),EDGES)
        subset=tuple(steps[0])
        self.assertEqual([{k:r[k] for k in subset} for r in json.loads(tape)["rows"]],steps)


if __name__=="__main__":
    unittest.main()
