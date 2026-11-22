"""CPU-only synthetic controls for the frozen GMATCH execution and analysis."""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import math
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch
from pathlib import Path

from native_fit import capacity, completed_prefix, observed_step
from run_gmatch import CalibrationIneligible, canonical_rows, check_coefficient, report_ineligible, seal_calibration
from compare import pruned_stats


class Eligibility(unittest.TestCase):
    def data(self, coefficient=2.0):
        steps=[{"step":i+1,"batch_sha256":str(i)} for i in range(4)]
        anchors=[{"anchor_index":i,"window_digest":str(i),"sparse_sq":float(i+1),
                  "covered_sq":float(i+1)*(coefficient/4)**2} for i in range(4)]
        return {"anchors":anchors,"lambda_sparse":coefficient,"sum_sparse_sq":10.,
                "sum_covered_sq":math.fsum(x["covered_sq"] for x in anchors),"joint_scaled_norm_ratio":1.},steps

    def test_inclusive_limits_and_exact_bound_tape(self):
        for x in (.05,2.,3.2):
            self.assertEqual(check_coefficient(*self.data(x)),x)
        for x in (.04999,3.20001,0,float("inf")):
            with self.assertRaises(ValueError):
                check_coefficient(*self.data(x))
        result,steps=self.data()
        result["anchors"][1]["window_digest"]="wrong"
        with self.assertRaises(ValueError):
            check_coefficient(result,steps)

    def test_strength_requires_valid_energy_and_one_percent_match(self):
        for bad in (0.,float("nan")):
            result,steps=self.data()
            result["anchors"][0]["sparse_sq"]=bad
            with self.assertRaises(ValueError):
                check_coefficient(result,steps)
        result,steps=self.data()
        result["lambda_sparse"]=2.022
        result["joint_scaled_norm_ratio"]=1.011
        with self.assertRaises(ValueError):
            check_coefficient(result,steps)

    def test_json_callback_shapes_and_ineligible_record(self):
        live=[{"positions":(1,2),"ordered_edges":[(0,1),(0,1)]}]
        callback=json.loads(json.dumps(live))
        self.assertNotEqual(callback,live)
        self.assertEqual(canonical_rows(callback),canonical_rows(live))
        result,steps=self.data(3.25)
        written=[]
        with self.assertRaises(ValueError):
            seal_calibration("meter",result,steps,lambda p,row:written.append(deepcopy(row)))
        self.assertEqual(len(written),1)
        self.assertFalse(written[0]["eligible_for_fit"])
        result,steps=self.data(1.25)
        verified=seal_calibration("meter",result,steps,lambda p,row:written.append(deepcopy(row)))
        self.assertEqual([row["eligible_for_fit"] for row in written],[False,False,True])
        self.assertEqual(verified["lambda_sparse"],1.25)

    def test_full_cpu_result_shape_ineligible_zero_fit_kept(self):
        result,steps=self.data(5.263012105120266)
        written=[]
        with self.assertRaises(CalibrationIneligible) as context:
            seal_calibration("meter",result,steps,lambda _p,row:written.append(deepcopy(row)))
        saved={**written[0],"four_anchor_fit_target_presentations":1087,"elapsed_synchronized_wall_s":7.}
        with patch("run_gmatch.read",return_value=saved), patch("run_gmatch.sha",return_value="hash"), patch("run_gmatch.Path.exists",return_value=False):
            report=report_ineligible(Path("study"),N(attempts=0,eval_attempted=0),context.exception)
            self.assertEqual((report["status"],report["calibration_anchors"],report["physical_fit_attempts"],
                              report["scored_targets"]),("ineligible",4,0,0))
            with self.assertRaises(ValueError):
                report_ineligible(Path("study"),N(attempts=1,eval_attempted=0),context.exception)



    def test_capacity_before_charge_and_terminal_evaluation(self):
        self.assertTrue(capacity(126,129,3))
        self.assertFalse(capacity(127,130,3))
        for sample in ((126,130,4),(127,131,4),(127,132,5),(126,127,0)):
            with self.assertRaises(ValueError):
                capacity(*sample)


    def test_charged_resume_prefix_is_same_cursor_after_skip(self):
        arm="gmatch"
        row={"owned_targets":5,"batch_sha256":"same"}
        common={"logical_step":1,**row}
        events=[{**common,"charged_attempt":1,"observation":{"outcome":"amp_skip","optimizer_step_calls":0,
                "adam_step_before":0,"adam_step_after":0,"rng_restored_after_skip":True}},
                {**common,"charged_attempt":2,"observation":{"outcome":"applied","optimizer_step_calls":1,
                "adam_step_before":0,"adam_step_after":1}}]
        charges=[{"logical_step":1,"global_attempt":i,"arm":arm,"expected_owned_targets":5} for i in (1,2)]
        self.assertEqual(completed_prefix(events,charges,arm,[row]),(1,5,1))
        events[1]["batch_sha256"]="wrong"
        with self.assertRaises(ValueError):
            completed_prefix(events,charges,arm,[row])



class NativeObserver(unittest.TestCase):
    def example(self, skip, moved=False, mismatch=False):
        state=N(step=8, version=0, moments="original", rng=42, scale=65536)
        p=N(device="mock-cuda",grad=None)
        student=N(parameters=lambda:iter([p]))
        teacher=N(parameters=lambda:iter([p]))
        torch=N(cuda=N(**{k:(lambda d:0) for k in ("synchronize","memory_allocated","memory_reserved",
                                                    "reset_peak_memory_stats","max_memory_allocated","max_memory_reserved")}))
        def digest(x):
            return sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
        support={"keys":[],"pairs":[[0,1],[0,1]],"triples":[]}
        signal={"optimizer_step_calls":0,"amp_found_inf":[]}
        @contextmanager
        def observe(*_):
            yield signal
        def run(*_):
            state.rng+=1
            if skip:
                signal["amp_found_inf"]=[("cuda:0",1.)]
                state.scale//=2
                if moved:
                    state.moments="changed"
            else:
                signal.update(optimizer_step_calls=1,amp_found_inf=[("cuda:0",0.)])
                state.step+=1
                state.version+=1
            return {"relation":support,"valid_targets":5,"optimizer_applied":not skip,
                    "scale_before":65536,"scale_after":state.scale}
        observer=N(signature=lambda *args:([state.step],[(state.version,state.moments)]),
                   rng_state=lambda *_:state.rng,restore_rng=lambda a,b,c:setattr(state,"rng",c),
                   rng_hashes=lambda x:x,observe_scaler=observe)
        scaler=N(state_dict=lambda:{"scale":state.scale,"backoff_factor":.5})
        expected={"relation_sha256":"wrong" if mismatch else digest(support),"pair_occurrences":2,"owned_targets":5}
        cmd=lambda:observed_step(N(torch=torch,digest=digest),N(train_update=run),observer,teacher,student,None,
                      scaler,[],0,{"native_training":{"language":{}},"losses":{}},None,expected)
        return cmd,state

    def test_overflow_keeps_cursor_and_moments_and_restores_rng(self):
        cmd,state=self.example(True)
        _,receipt=cmd()
        self.assertEqual((state.step,state.scale,state.moments,state.rng),(8,32768,"original",42))
        self.assertEqual((receipt["outcome"],receipt["optimizer_step_calls"]),("amp_skip",0))
        self.assertTrue(receipt["rng_restored_after_skip"])

    def test_native_apply_once_and_reject_mutation_or_wrong_support(self):
        cmd,state=self.example(False)
        _,receipt=cmd()
        self.assertEqual((state.step,state.scale,state.rng),(9,65536,43))
        self.assertEqual(receipt["optimizer_step_calls"],1)
        for cmd,_ in (self.example(True,moved=True),self.example(False,mismatch=True)):
            with self.assertRaises(ValueError):
                cmd()


class PairedReduction(unittest.TestCase):
    def test_token_weighted_signed_loo(self):
        x={"a":(1,1.),"b":(3,9.),"c":(4,8.)}
        y={"a":(1,2.),"b":(3,6.),"c":(4,8.)}
        result=pruned_stats(x,y,["a","b","c"])
        self.assertEqual(result["candidate_minus_control_nats"],.25)
        self.assertEqual(result["leave_one_out_nats_by_article"],{"a":3/7,"b":-1/5,"c":.5})


if __name__=="__main__":
    unittest.main()
