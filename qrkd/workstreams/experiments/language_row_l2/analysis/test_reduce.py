"""Use sealed historical controls plus synthetic terminals to exercise the reducer."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from unittest.mock import patch
import unittest
import zipfile

import reduce as reader


def raw(value):
    return json.dumps(value,allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def as_rows(values):
    return b"\n".join(raw(v) for v in values)+b"\n"


class Returns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu=json.loads(reader.git_blob(reader.CPU_REF,reader.CPU_PATH+"calibration.json",reader.CPU_CAL_SHA))
        cls.witness=json.loads((reader.HERE.parents[1]/"language_utility"/"analysis"/"training-witness.json").read_bytes())

    def make(self, complete):
        calibration=deepcopy(self.cpu)
        calibration["device"]="cuda:0"
        if not complete:
            for row in calibration["anchors"]:
                row["row_l2_weighted_l2"]*=.001
            original=calibration["decision"]
            original["four_row_l2_to_base_ratios"]=[r["row_l2_weighted_l2"]/r["ordinary_l2"] for r in calibration["anchors"]]
            original["median_row_l2_to_base"]=reader.statistics.median(original["four_row_l2_to_base_ratios"])
            original["inside_registered_band"]=False
        calibration.update(compiled_plan_sha256=reader.PLAN,physical_fit_only_target_presentations=1087,wall_s_synchronized=5.)
        median=calibration["decision"]["median_row_l2_to_base"]
        status="complete" if complete else "ineligible"
        hw={"name":"NVIDIA GeForce RTX 4070 Laptop GPU","memory.total":"8188","driver_version":"610.60","fingerprint_sha256":"fixture"}
        gate={"execution_id":reader.EXECUTION,"fixed_coefficient":.025,"owner":{"gpu":hw},
               "cpu_eligibility":{"calibration_sha256":reader.CPU_CAL_SHA,"input_sha256":reader.CPU_INPUT_SHA}}
        gh=sha(raw(gate))
        calibration["gate_sha256"]=gh
        outer={"elapsed_process_s":100.,"exit_code":0,"job_active_processes_at_exit":0,"gate_sha256":gh,
               "native_exit_status":status}
        result={"status":status,"execution_id":reader.EXECUTION,"gate_sha256":gh,"coefficient":.025,
                "whole_invocation_wall_s":92.,"physical_fit_attempts":0,"applied_updates":0,"development_targets":0,
                "cpu_median_ratio":self.cpu["decision"]["median_row_l2_to_base"],"gpu_median_ratio":median}
        journal=[]
        start=datetime(2026,1,1,tzinfo=timezone.utc)
        def event(**kw):
            journal.append({"gate_sha256":gh,"segment":"fixture","utc":(start+timedelta(milliseconds=len(journal))).isoformat(),**kw})
        event(event="launch")
        files={"gate.json":raw(gate),"calibration.json":raw(calibration),
               "provenance.json":raw({"actual_device":hw,"gate_sha256":gh}),
               "calibration-anchors.jsonl":as_rows(calibration["anchors"])}
        if complete:
            blob=reader.git_blob(reader.LU,reader.LU_PEER+"native-analysis.zip",reader.LU_ARCHIVE)
            with zipfile.ZipFile(io.BytesIO(blob)) as source:
                old=reader.rows(source.read("W2-LU1-R1/registered_trig_r1/optimizer-steps.jsonl"))
            ref,path,h,_=reader.CONTROLS["registered_trig_r1"]
            endpoint=json.loads(reader.git_blob(ref,path,h))
            endpoint["arm"]=reader.ARM
            attempts=[]
            for i,(w,v) in enumerate(zip(self.witness["steps"],old,strict=True),1):
                values=v["values"]
                if abs(values["objective"]-(.5*values["task_ce_sum"]+.5*values["kd_sum"])/w["owned_targets"]-
                       .025*values["relation"]["raw_losses"]["relation"])>1e-6:
                    raise AssertionError("Unexpected historical full-objective residual.")
                event(event="update_attempt",arm=reader.ARM,logical_step=i,global_attempt=i,
                      expected_owned_targets=w["owned_targets"])
                obs={"outcome":"applied","optimizer_step_calls":1,"adam_step_before":i-1,"adam_step_after":i,
                     "amp_before":{"scale":65536.},"amp_after":{"scale":65536.},"amp_found_inf":[["cuda:0",0.]],
                     "synchronized_native_step_s":.25,"gpu_memory_bytes":{"peak_allocated":1024,"peak_reserved":2048}}
                attempts.append({"logical_step":i,"charged_attempt":i,"batch_sha256":w["batch_sha256"],
                    "owned_targets":w["owned_targets"],"values":values,"observation":obs})
            identity={"gate_sha256":gh,"ownership_sha256":reader.OWNERS,"plan_sha256":reader.PLAN,"fit_tape_sha256":reader.TAPE,
                      "actual_device":hw,"gpu_calibration_sha256":sha(files["calibration.json"])}
            fit={"applied_updates":127,"owned_training_targets":32976,"attempted_updates":127,"amp_skipped_attempts":0,
                 "scientific_pair_occurrences":507,"physical_fit_target_presentations":32976,
                 "checkpoint_sha256":"fixture","endpoint":endpoint}
            files.update({"identity.json":raw(identity),reader.ARM+"/endpoint-0127.json":raw(endpoint),
                          reader.ARM+"/fit-attempts.jsonl":as_rows(attempts),reader.ARM+"/complete.json":raw(fit)})
            for i,row in enumerate(endpoint["articles"]):
                files[reader.ARM+f"/dev-step-0127/article-{i:02d}.json"]=raw(row)
                event(event="evaluation_attempt",arm=reader.ARM,logical_step=127,doc_id=row["article_id"],
                      owned_targets=row["per_article"]["valid_tokens"])
            result["fit"]=fit
        event(event="exit",status=status,attempted_updates=127 if complete else 0,
              evaluation_target_reserve=118080 if complete else 0,total_charged_s=90.,exceeded_allocation=False)
        files.update({"budget.jsonl":as_rows(journal),"latest-run-status.json":raw(result)})
        return files,gh,outer

    def run_return(self, files,gate_sha,outer):
        packed=io.BytesIO()
        with zipfile.ZipFile(packed,"w") as saved:
            for name,value in files.items():
                saved.writestr(reader.EXECUTION+"/"+name,value)
        with zipfile.ZipFile(packed) as saved:
            return reader.terminal(saved,gate_sha,outer)

    def test_complete_native_shaped_comparison(self):
        files,gh,outer=self.make(True)
        result=self.run_return(files,gh,outer)
        self.assertEqual((result["unique_applied_updates"],result["fit_targets"],result["edges"],result["scored_targets"]),
                         (127,32976,507,118080))
        same=result["comparisons"]["registered_trig_r1"]
        self.assertEqual(same["primary_28"]["candidate_minus_control_nats"],0.)
        self.assertEqual(same["fixed_span_26"]["owned_targets"],115741)
        self.assertEqual(same["primary_28"]["paired_article_percentile_95pct_nats"]["bounds"],[0.,0.])
        self.assertEqual(result["fit_observations"]["peak_reserved_bytes"],2048)

    def test_ineligible_stays_score_blind_and_rejects_activity(self):
        files,gh,outer=self.make(False)
        with patch("reduce.documents",side_effect=AssertionError("Score inputs accessed")):
            result=self.run_return(files,gh,outer)
            self.assertEqual((result["status"],result["physical_attempts"],result["scored_targets"]),
                             ("ineligible",0,0))
            files[reader.ARM+"/unapproved.json"]=b"{}"
            with self.assertRaises(ValueError):
                self.run_return(files,gh,outer)

    def test_invalid_attempt_hash_and_bad_clock_fail(self):
        files,gh,outer=self.make(True)
        name=reader.ARM+"/fit-attempts.jsonl"
        seq=reader.rows(files[name])
        seq[5]["batch_sha256"]="wrong"
        files[name]=as_rows(seq)
        with self.assertRaises(ValueError):
            self.run_return(files,gh,outer)
        files,gh,outer=self.make(False)
        outer["elapsed_process_s"]=901.
        with self.assertRaises(ValueError):
            self.run_return(files,gh,outer)


if __name__=="__main__":
    unittest.main()
