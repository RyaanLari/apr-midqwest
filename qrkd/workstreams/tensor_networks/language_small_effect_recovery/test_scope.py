import copy
import json
from pathlib import Path
import unittest
from scope import CAND, KD, DEV, classify, forecast, journal


class Boundaries(unittest.TestCase):
    def setUp(self):
        roster=Path(__file__).resolve().parents[1]/"language_small_effect_roster/roster.json"
        self.rows=json.loads(roster.read_bytes())["confirmation"][:11]
        self.cells=[dict(seed=p["master_seed"],arm=a,state="sealed",attempts=127,
                         applied=127,skips=0,evaluated_targets=DEV) for p in self.rows for a in p["arm_order"]]
        self.cells[-2].update(state="partial_fit",attempts=97,applied=96,skips=1,evaluated_targets=0,
                              checkpoint={"applied":96,"attempts":97,"skips":1})
        self.cells[-1].update(state="untouched",attempts=0,applied=0,evaluated_targets=0)

    def test_jobs(self):
        suffix=classify(self.rows,self.cells)
        x=forecast(suffix,dict(fit_s_per_arm=50.,score_s_per_arm=6.,setup_s_per_arm=1.))
        self.assertEqual(x["missing_updates"],158)
        self.assertEqual(x["missing_evaluation_targets"],2*DEV)
        self.assertEqual(x["missing_arms"],2)

    def test_no_silent_restart_or_subset(self):
        for variant in ("skip_cap","orphan","cursor","unstarted_charge","missing","order","partial_scored","complete"):
            c=copy.deepcopy(self.cells)
            if variant=="skip_cap": c[-2].update(attempts=100,skips=4)
            if variant=="orphan": c[-2].update(attempts=98)
            if variant=="cursor": c[-2]["checkpoint"]["applied"]=95
            if variant=="unstarted_charge":c[-1]["evaluated_targets"]=1
            if variant=="missing":c.pop()
            if variant=="order":c.reverse()
            if variant=="partial_scored":c[-2]["evaluated_targets"]=5
            if variant=="complete":
                for a in c[-2:]:a.update(state="sealed",attempts=127,applied=127,skips=0,evaluated_targets=DEV)
            with self.subTest(variant=variant),self.assertRaises(ValueError):classify(self.rows,c)

    def test_skip_keeps_scientific_tape(self):
        w=[{"owned_targets":256,"batch_sha256":"batch-0","relation_sha256":"rel-0"}]
        base=dict(logical_step=1,owned_targets=256,batch_sha256="batch-0",reference_relation_sha256="rel-0")
        tr=[dict(base,arm_attempt=1,charged_attempt=10,observation=dict(outcome="amp_skip",optimizer_step_calls=0,
              adam_step_before=0,adam_step_after=0,retry_rng_hashes=["cpu","cuda"],amp_before={"scale":16},
              amp_after={"scale":8})),dict(base,arm_attempt=2,charged_attempt=11,observation=dict(outcome="applied",
              optimizer_step_calls=1,adam_step_before=0,adam_step_after=1))]
        charges=[dict(logical_step=1,expected_owned_targets=256,global_attempt=i) for i in (10,11)]
        self.assertEqual(journal(tr,charges,w),[(0,0,0,0),(0,1,1,256),(1,1,2,512)])
        bad=copy.deepcopy(tr);bad[1]["reference_relation_sha256"]="wrong"
        with self.assertRaises(ValueError):journal(bad,charges,w)


if __name__=="__main__":
    unittest.main(verbosity=2)
