"""Outcome-free tests for physical versus retained MiniLM update accounting."""

from copy import deepcopy
import unittest

import verify_recovery as check


def case(extra_skips=1):
    witness=check.read(check.UTILITY/"analysis"/"training-witness.json")["steps"]
    old=[]
    charged=[]
    owned=0
    for i,w in enumerate(witness[:46],1):
        n=w["owned_targets"]
        charged.append({"logical_step":i,"expected_owned_targets":n})
        owned+=n
        if i<=45:
            old.append({"step":i,"charged_global_attempt":i,"owned_so_far":owned,"values":{
              "valid_targets":n,"optimizer_applied":True,"scale_before":65536.0,"scale_after":65536.0,
              "relation":{"source_fixture":"fabricated tokens only"},"objective":8.0}})
    canonical=deepcopy(old)
    attempts=[]
    recovered=[]
    amp={"scale":65536.0,"growth_factor":2.0,"backoff_factor":.5,"growth_interval":2000,"_growth_tracker":32}
    dose=11723
    for step in range(33,128):
        w=witness[step-1]
        n=w["owned_targets"]
        for skip in ([True]*extra_skips if step==46 else [])+[False]:
            index=len(attempts)+1
            attempts.append({"logical_step":step,"global_attempt":index,"expected_owned_targets":n})
            after={**amp,"_growth_tracker":0 if skip else amp["_growth_tracker"]+1,
                   "scale":amp["scale"]*.5 if skip else amp["scale"]}
            val={"valid_targets":n,"optimizer_applied":not skip,"scale_before":amp["scale"],"scale_after":after["scale"],
                 "relation":{"source_fixture":"fabricated tokens only"},"objective":8.0}
            row={"logical_cursor_before_attempt":step-1,"logical_step":step,"values":val,
                 "recovery_global_attempt":index,"batch_sha256":w["batch_sha256"],"native_physical_presentation_targets":n,
                 "use":"reconstruct_recorded_prefix" if step<=45 else "advance_retained_tape",
                 "diagnostic":{"semantic_call_count":1,"relation_receipt_present":True,"teacher_detached":True,
                    "student_qkv_has_graph":True,"adam_step_counters_before":[step-1]*76,"adam_step_counters_after":[step-int(skip)]*76,
                    "amp_state_before":amp,"amp_state_after":after,"amp_found_inf":[["fixture",int(skip)]],
                    "outcome":"amp_skip" if skip else "applied","optimizer_step_calls":int(not skip),
                    "rng_restored_after_verified_skip":skip,"model_sha256_before":"a","model_sha256_after":"a",
                    "adam_state_sha256_before":"b","adam_state_sha256_after":"b"}}
            amp=after
            if step<=45:
                row["exact_recorded_scientific_trace_match"]=True
            elif not skip:
                dose+=n
                canonical.append({"step":step,"physical_recovery_attempt":index,"charged_global_attempt":46+index,
                                  "owned_so_far":dose,"values":val})
            recovered.append(row)
    return witness,old,charged,attempts,recovered,canonical


class MeterTests(unittest.TestCase):
    def test_full_synthetic_trajectory_and_one_skip(self):
        witness,old,charged,attempts,recovery,canonical=case()
        check.old_trace(old,charged,witness)
        metered,rows=check.replay_trace(old,attempts,recovery,canonical,witness)
        self.assertEqual(metered["replayed_already_applied_updates"],13)
        self.assertEqual(metered["physical_optimizer_applications_total"],140)
        self.assertEqual(metered["physical_fit_attempts_total"],142)
        self.assertEqual(metered["physical_fit_target_presentations_total"],36846)
        self.assertEqual([row["outcome"] for row in rows],["amp_skip","applied"])

    def test_reports_no_reproduced_skip_without_invention(self):
        witness,old,_,attempts,recovery,canonical=case(extra_skips=0)
        metered,rows=check.replay_trace(old,attempts,recovery,canonical,witness)
        self.assertEqual(metered["skipped_recovery_amp_attempts"],0)
        self.assertEqual([r["outcome"] for r in rows],["applied"])

    def test_replay_hash_and_scientific_values_lose_admission_if_changed(self):
        witness,old,_,attempts,recovery,canonical=case()
        changed=deepcopy(recovery)
        changed[4]["batch_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"changed its input"):
            check.replay_trace(old,attempts,changed,canonical,witness)
        changed=deepcopy(recovery)
        changed[4]["values"]["objective"]=9
        with self.assertRaisesRegex(ValueError,"changed a scientific field"):
            check.replay_trace(old,attempts,changed,canonical,witness)

    def test_skip_needs_unchanged_adam_digest_and_cursor(self):
        witness,old,_,attempts,recovery,canonical=case()
        changed=deepcopy(recovery)
        changed[13]["diagnostic"]["adam_state_sha256_after"]="drift"
        with self.assertRaisesRegex(ValueError,"Adam moment"):
            check.replay_trace(old,attempts,changed,canonical,witness)
        changed=deepcopy(recovery)
        changed[14]["logical_cursor_before_attempt"]=46
        with self.assertRaisesRegex(ValueError,"moved the tape"):
            check.replay_trace(old,attempts,changed,canonical,witness)

    def test_eighth_skip_prevents_another_attempt(self):
        witness,old,_,attempts,recovery,canonical=case(extra_skips=8)
        with self.assertRaisesRegex(ValueError,"aggregate capacity"):
            check.replay_trace(old,attempts,recovery,canonical,witness)

    def test_budget_terminal_and_forbidden_second_segment(self):
        common={"segment":"X","gate_sha256":"hash"}
        rows=[{**common,"event":"launch","pid":1000},
              {**common,"event":"update_attempt","global_attempt":1,"arm":check.ARM,"logical_step":1},
              {**common,"event":"exit","status":"failed","elapsed_seconds":1.25,"total_charged_s":1.25,
               "attempted_updates":1,"evaluation_target_reserve":0,"exceeded_allocation":False}]
        self.assertEqual(check.metered_budget(rows,"hash","failed")[-2:],(1.25,1000))
        rows[1]["segment"]="wrong"
        with self.assertRaisesRegex(ValueError,"one closed allocation"):
            check.metered_budget(rows,"hash","failed")


if __name__=="__main__":
    unittest.main(verbosity=2)
