"""Outcome-free numerical and negative-fixture checks for the W2-LU1 verifier."""

from copy import deepcopy
import math
from pathlib import Path
import unittest

import verify as v


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.names=("fake:a","fake:b","fake:c")
        self.specs=[{"document_id":k,"owned_targets":n} for k,n in zip(self.names,(100,1,4),strict=True)]
        self.ledger=v.digest(v.owners(self.specs))

    def endpoint(self, arm, totals):
        rows=[]
        for doc,total in zip(self.specs,totals,strict=True):
            n,name=doc["owned_targets"],doc["document_id"]
            local=v.digest([(name,i) for i in range(1,n+1)])
            rows.append({"article_id":name,"dev_ids_sha256":self.ledger,"per_article":{
                        "valid_tokens":n,"owned_key_sha256":local,"nll_precision":"float64",
                        "attention_execution":"independent right-padded public causal rows",
                        "total_nll":total,"mean_nll":total/n,"perplexity":math.exp(total/n),
                        "documents":[{"id":name,"owned_targets":n,"nll_sum":total}]}})
        return {"arm":arm,"step":127,"articles":rows,**v.statistics_for(totals,self.specs)}

    def test_pooled_nll_ppl_and_all_three_contrasts(self):
        totals={"ordinary_kd":[300,3,12],"registered_trig_r1":[290,5,12],"candidate_trig_r1":[270,8,12]}
        for arm, values in totals.items():
            self.assertEqual(v.verify_endpoint(self.endpoint(arm,values),arm,self.specs,self.ledger)[0],values)
        out=v.compare(totals,self.specs,self.specs[1:])
        self.assertEqual([r["primary"]["delta_nats_per_token"] for r in out],[-25/105,-8/105,-17/105])
        self.assertEqual(out[0]["primary"]["perplexity_ratio"],math.exp(-25/105))
        self.assertEqual(out[0]["span_sensitivity"]["delta_nats_per_token"],1.0)
        self.assertEqual(out[0]["median_article_delta_nats_per_token"],0)
        self.assertEqual(out[0]["improved_articles"],1)
        self.assertEqual(out[0]["worsened_articles"],1)
        self.assertEqual(out[0]["tied_articles"],1)
        self.assertEqual(out[0]["leave_one_article_out_weighted_delta_range"],[-30/104,1.0])
        self.assertAlmostEqual(math.fsum(r["signed_contribution_to_pooled_delta"] for r in out[0]["article_deltas"]),
                               -25/105)

    def test_omitted_article_rejected(self):
        art=self.endpoint("ordinary_kd",[300,3,12])
        art["articles"].pop()
        with self.assertRaisesRegex(ValueError,"Missing"):
            v.verify_endpoint(art,"ordinary_kd",self.specs,self.ledger)

    def test_reordered_article_rejected_even_if_count_and_total_match(self):
        art=self.endpoint("ordinary_kd",[300,3,12])
        art["articles"][0],art["articles"][1]=art["articles"][1],art["articles"][0]
        with self.assertRaisesRegex(ValueError,"reordered"):
            v.verify_endpoint(art,"ordinary_kd",self.specs,self.ledger)

    def test_changed_per_article_owner_hash_rejected(self):
        art=self.endpoint("ordinary_kd",[300,3,12])
        art["articles"][0]["per_article"]["owned_key_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"owner identity"):
            v.verify_endpoint(art,"ordinary_kd",self.specs,self.ledger)

    def test_practical_boundary_ulp_rule(self):
        self.assertEqual(v.practical_label(-(8.0-7.98),8,7.98),"inside_or_at_practical_band")
        self.assertEqual(v.practical_label(0.0200001,8,7.98),"observed_material_harm_for_left_this_seed")
        self.assertEqual(v.practical_label(-0.0200001,8,7.98),"observed_material_benefit_for_left_this_seed")

    def test_seeded_article_resampling(self):
        import numpy as np
        totals={"ordinary_kd":[300,3,12],"registered_trig_r1":[290,5,12],"candidate_trig_r1":[270,8,12]}
        def render():
            draws=np.random.Generator(np.random.PCG64(219837)).integers(0,3,size=(10_000,3))
            return v.compare(totals,self.specs,self.specs,draws)[0]["conditional_article_bootstrap_95pct"]
        first=render()
        self.assertEqual(first,render())
        self.assertEqual(first["draws"],10_000)
        self.assertLess(first["delta_nats_bounds"][0],-25/105)


class TapeTests(unittest.TestCase):
    def setUp(self):
        rel={"keys":[{"sample_id":"fit-01","document_id":"article","offset":7,"token_id":70},
                     {"sample_id":"fit-01","document_id":"article","offset":8,"token_id":3}],
             "pairs":[[0,1],[0,1]],"triples":[]}
        self.witness=[{"step":1,"owned_targets":8,"relation_sha256":v.digest(rel),"pair_occurrences":2}]
        self.log=[{"step":1,"charged_global_attempt":1,"owned_so_far":8,"wall_s":.5,"values":{
            "valid_targets":8,"optimizer_applied":True,"scale_before":65536,"scale_after":65536,
            "task_ce_sum":16,"kd_sum":8,"objective":1.9,"relation":{**rel,"raw_losses":{"relation":.1}}}}]

    def test_step_relation_and_objective(self):
        output=v.check_training(self.log,self.witness,4,0)
        self.assertEqual(output["applied_updates"],1)
        self.assertEqual(output["live_relation_updates"],1)
        self.assertEqual(output["max_logged_objective_abs_difference"],0)

    def test_changed_actual_semantic_token_rejected(self):
        wrong=deepcopy(self.log)
        wrong[0]["values"]["relation"]["keys"][0]["token_id"]=999
        with self.assertRaisesRegex(ValueError,"source token"):
            v.check_training(wrong,self.witness,4,0)

    def test_duplicate_pair_removal_rejected(self):
        wrong=deepcopy(self.log)
        wrong[0]["values"]["relation"]["pairs"].pop()
        with self.assertRaisesRegex(ValueError,"pair/tuple"):
            v.check_training(wrong,self.witness,4,0)

    def test_skipped_amp_and_wrong_update_dose_rejected(self):
        for key,replacement in (("valid_targets",7),("optimizer_applied",False)):
            wrong=deepcopy(self.log)
            wrong[0]["values"][key]=replacement
            with self.assertRaisesRegex(ValueError,"unapplied AMP"):
                v.check_training(wrong,self.witness,4,0)

    def test_wrong_coefficient_rejected(self):
        with self.assertRaisesRegex(ValueError,"locked KD"):
            v.check_training(self.log,self.witness,.025,0)

    def test_real_prescore_plan_witness_and_mutated_schedule(self):
        root=Path(__file__).parent
        plan=v.read(root.parent/"compiled-plan.json")
        witness=v.read(root/"training-witness.json")
        actual,subset=v.verify_plan(plan,witness)
        self.assertEqual(len(actual),28)
        self.assertEqual(len(subset),26)
        self.assertEqual(v.sha(root/"training-witness.json"),v.WITNESS_SHA)
        broken=deepcopy(plan)
        broken["workload"]["paired_endpoints"]["127"]["window_tape_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"Changed semantic compiled plan"):
            v.verify_plan(broken,witness)

    def test_exact_three_arm_attempt_ledger_and_changed_tape_row(self):
        root=Path(__file__).parent
        plan=v.read(root.parent/"compiled-plan.json")
        witness=v.read(root/"training-witness.json")
        docs,_=v.verify_plan(plan,witness)
        gate={"limits":{"max_utility_updates":381,"max_evaluation_targets":354240,"max_utility_wall_s":2100}}
        common={"segment":"synthetic","gate_sha256":"test"}
        history=[{**common,"event":"launch","prior_charged_wall_s":0}]
        index=0
        for arm in v.ORDER:
            for step in witness["steps"]:
                index+=1
                history.append({**common,"event":"update_attempt","arm":arm,"logical_step":step["step"],
                                "expected_owned_targets":step["owned_targets"],"global_attempt":index})
            for row in docs:
                history.append({**common,"event":"evaluation_attempt","arm":arm,"logical_step":127,
                                "doc_id":row["document_id"],"owned_targets":row["owned_targets"]})
        history.append({**common,"event":"exit","status":"complete","elapsed_seconds":123.0,
                        "total_charged_s":123.00001,"attempted_updates":381,
                        "evaluation_target_reserve":354240,"exceeded_allocation":False})
        result=v.check_budget(history,"test",gate,plan,witness,docs)
        self.assertEqual(result,{"segments":1,"charged_wall_s":123.0,"attempted_optimizer_updates":381,
                                 "charged_eval_targets":354240})
        wrong=deepcopy(history)
        wrong[1]["expected_owned_targets"]+=1
        wrong[2]["expected_owned_targets"]-=1
        with self.assertRaisesRegex(ValueError,"ordered train"):
            v.check_budget(wrong,"test",gate,plan,witness,docs)


if __name__=="__main__":
    unittest.main(verbosity=2)
