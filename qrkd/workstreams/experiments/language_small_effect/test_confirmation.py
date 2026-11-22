"""CPU-only boundaries for the locked fresh confirmation cohort."""

from copy import deepcopy
import json
import subprocess
import unittest

from run_confirmation import (ID, PRIMARY, N_MAX, ELIGIBLE, SCALE_90, THRESHOLD_TABLE, MASKED_RECEIVER, checked_roster,
                              storage_floor, validate_lock, validate_upstream)
from run_pilot import EXECUTION, PRIOR_WALL, ROSTER, TRUSTED_REVIEWER
from test_pilot import ROSTER_BLOB


class ConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roster=checked_roster(json.loads(subprocess.check_output(["git","show",ROSTER_BLOB])))
        cls.blind="a"*64
        cls.review="b"*64

    def acceptable(self,n):
        return {"execution_id":ID,"status":"locked_feasible","pilot_n":8,"n":n,"roster_sha256":ROSTER,
                "required_power_n":8,"required_precision_n":n,"primary_magnitude":PRIMARY,
                "ordered_confirmation_seed_ids":[r["master_seed"] for r in self.roster[:n]],
                "pilot_blind_receipt_sha256":self.blind,"independent_sd_cost_review_sha256":self.review,
                "masked_receiver_source_sha256":MASKED_RECEIVER,
                "no_pilot_scores_accessed":True,"fixed_before_outcome_unblinding":True,"pilot_outer_gpu_s":991.0,
                "pilot_sd_upper90":.00052,"wave_used_gpu_s":PRIOR_WALL+991.0,
                "other_live_reservations_s":0,"reserved_outer_gpu_s":150*n}

    def test_locked_first_n_full_cohort_with_budget(self):
        for n in (8,21,N_MAX):
            lock=self.acceptable(n)
            rows,limit=validate_lock(lock,self.roster,self.blind,self.review)
            self.assertEqual(rows,self.roster[:n])
            self.assertEqual(limit["max_utility_wall_s"],150*n)
            self.assertEqual(limit["max_utility_updates"],262*n)
            self.assertEqual(limit["max_evaluation_targets"],236160*n)
        self.assertGreater(storage_floor(N_MAX),52_500_000_000)

    def test_raw_component_below_cohort_floor(self):
        for power,width,final in ((3,5,8),(2,21,21),(25,7,25)):
            with self.subTest(power=power,width=width,final=final):
                lock={**self.acceptable(final),"required_power_n":power,"required_precision_n":width}
                self.assertEqual(len(validate_lock(lock,self.roster,self.blind,self.review)[0]),final)

    def test_reconcile_both_signed_contents_before_admission(self):
        s=.000331
        lock={**self.acceptable(10),"pilot_sd_upper90":s*SCALE_90,"required_power_n":5}
        common={"status":ELIGIBLE,"n_required_within_cap":10,"confirmation_n":10,
                "all_pilot_gpu_wall_s":991.0,"remaining_uncommitted_wave_s":14400-lock["wave_used_gpu_s"],
                "reserved_s_per_confirmatory_pair":150.0,"required_confirmation_wall_s":1500.0,
                "available_confirmation_wall_s":10800.0}
        blind={**common,"schema":EXECUTION+"-masked-variance-v1","scope":"variance-only fixed 28-article panel",
               "roster_sha256":ROSTER,"threshold_sha256":THRESHOLD_TABLE,"scope_verified":True,
               "source_sha256":MASKED_RECEIVER,"escrow_sha256":"d"*64,"complete_pairs":8,"complete_arms":16,
               "owners_per_arm":118080,"applied_per_arm":127,"sample_sd_nats":s,"sigma_upper90_nats":s*SCALE_90,
               "empirical_zero_sd":False}
        independent={**common,"execution_id":EXECUTION,"stage":"masked_variance_decision","reviewer_id":TRUSTED_REVIEWER,
                     "pilot_blind_receipt_sha256":self.blind,"power_required_n_2_to_72":5,
                     "precision_required_n_2_to_72":10,"pilot_sample_sd_nats":s,"upper_sd90":s*SCALE_90}
        validate_upstream(lock,blind,independent)
        for change in (
            {"status":"no_confirmation_required_wall_exceeds_available"},
            {"confirmation_n":0},{"confirmation_n":29},{"n_required_within_cap":29},
            {"all_pilot_gpu_wall_s":993.0},{"sigma_upper90_nats":.001},{"available_confirmation_wall_s":10400.0},
            {"publication_exposes":["forbidden data"]},
            {"source_sha256":"6cf6853540582f4736db7848324bb4fdd8c5376a1e36666ed6d052a8e4970122"},
        ):
            with self.subTest(blind=change), self.assertRaises(ValueError):
                validate_upstream(lock,{**blind,**change},independent)
        for change in (
            {"power_required_n_2_to_72":8},{"precision_required_n_2_to_72":11},{"required_confirmation_wall_s":4350},
            {"pilot_blind_receipt_sha256":"e"*64},{"upper_sd90":.001},{"n_required_within_cap":29},
        ):
            with self.subTest(independent=change), self.assertRaises(ValueError):
                validate_upstream(lock,blind,{**independent,**change})

    def test_reject_smaller_n_or_moved_seed_prefix(self):
        lock=self.acceptable(12)
        for fix in (
            {"required_precision_n":13},
            {"required_power_n":1},
            {"required_precision_n":73},
            {"required_precision_n":None},
            {"ordered_confirmation_seed_ids":list(reversed(lock["ordered_confirmation_seed_ids"]))},
            {"n":11},
            {"pilot_n":7},
            {"masked_receiver_source_sha256":"a"*64},
            {"status":"locked_infeasible"},
            {"fixed_before_outcome_unblinding":False},
            {"no_pilot_scores_accessed":False},
        ):
            with self.subTest(fix=fix), self.assertRaises(ValueError):
                validate_lock({**lock,**fix},self.roster,self.blind,self.review)

    def test_reject_omitted_physical_time_or_excess_reservation(self):
        lock=self.acceptable(72)
        for fix in (
            {"pilot_outer_gpu_s":1200.1},
            {"week_spend_ignored":True,"wave_used_gpu_s":PRIOR_WALL},
            {"other_live_reservations_s":4000},
            {"reserved_outer_gpu_s":11000},
            {"reserved_outer_gpu_s":10000},
            {"independent_sd_cost_review_sha256":"c"*64},
        ):
            with self.subTest(fix=fix), self.assertRaises(ValueError):
                validate_lock({**lock,**fix},self.roster,self.blind,self.review)


if __name__=="__main__":
    unittest.main()
