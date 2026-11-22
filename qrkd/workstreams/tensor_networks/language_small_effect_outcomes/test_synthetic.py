"""Only synthetic numerical outcomes; original public roster and article identities."""
import argparse
import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from compact import article_value, compact
import reduce as r


def write(path, obj):
    raw = (json.dumps(obj,allow_nan=False)+"\n").encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)
    return r.sha(raw)


def fixture(base, stage, roster, articles):
    pairs = []
    for spec in roster[stage][:8]:
        i, seed = spec["index"], spec["master_seed"]
        root = base/"escrow"/f"seed-{seed}"
        init = r.sha(str(seed).encode())
        init_sha = write(root/"initial-state.json",{"synthetic_state":init})
        seal = {"seed":seed,"index":i,"arm_order":spec["arm_order"],"initialization_sha256":init,
                "teacher_sha256":r.TEACHER,"fit_tape_sha256":r.TAPE,
                "development_ownership_sha256":r.OWNERS,"arm_complete_sha256":{},
                "paired_initial_state_sha256":init_sha}
        for arm in spec["arm_order"]:
            label = f"seed-{seed}/{arm}"
            rows, hashes = [], []
            for j,ref in enumerate(articles):
                # Concentrate one shift in each excluded article and another on the first article.
                term = (i-4)/1024 + (1. if ref["id"] in r.EXCLUDE else -.5 if j == 0 else 0.)
                v = ref["owned"]*(4 + i/8 + (term if arm == r.CAND else 0.))
                avg = v/ref["owned"]
                side = {"article_id":ref["id"],"dev_ids_sha256":r.OWNERS,"per_article":{
                    "documents":[{"id":ref["id"],"owned_targets":ref["owned"],"nll_sum":v}],
                    "nll_precision":"float64","attention_execution":"independent right-padded public causal rows",
                    "valid_tokens":ref["owned"],"owned_key_sha256":ref["keys"],"total_nll":v,
                    "mean_nll":avg,"perplexity":math.exp(avg)}}
                hashes.append(write(root/arm/"dev-step-0127"/f"article-{j:02d}.json",side))
                rows.append(side)
            total = math.fsum(row["per_article"]["total_nll"] for row in rows)
            ep = {"arm":label,"step":127,"nll_sum":total,"mean_nll":total/118080,
                  "perplexity":math.exp(total/118080),"owned_targets":118080,"articles":rows}
            complete = dict(seed=seed,arm=arm,label=label,coefficient=.025 if arm==r.CAND else 0.,
                scientific_updates=127,owned_training_targets=32976,relation_occurrences=507 if arm==r.CAND else 0,
                owned_development_targets=118080,initialization_sha256=init,teacher_sha256=r.TEACHER,
                fit_tape_sha256=r.TAPE,ownership_sha256=r.OWNERS,physical_attempts=128,
                verified_amp_skips=1,physical_training_target_presentations=32976+256,
                endpoint_sha256=write(root/arm/"endpoint-0127.json",ep),article_sha256=hashes)
            seal["arm_complete_sha256"][arm]=write(root/arm/"complete.json",complete)
        pairs.append({"seed":seed,"seal_sha256":write(root/"seal.json",seal)})
    if stage == "pilot":
        status = {"pairs":pairs,"pairs_completed":8,"arms_completed":16,"status":"complete",
                  "physical_attempts_precharged":16*128,"development_targets_precharged":16*118080}
    else:
        closing = [dict(row,index=i,physical_attempts=256) for i,row in enumerate(pairs,1)]
        closing_sha = write(base/"escrow"/"closing-index.json",closing)
        status = {"status":"complete","locked_n":8,"pairs_closed":8,"arms_closed":16,
                  "physical_attempts":16*128,"score_targets":16*118080,"cohort_commitment_sha256":closing_sha}
    job_sha = write(base/"outer.json",{"read_only_fake_job":{"wall_s":321. if stage=="pilot" else 777.}})
    job = {"allocation_id":"synthetic-"+stage,"outer":"outer.json","outer_sha256":job_sha,
           "seconds_path":["read_only_fake_job","wall_s"]}
    return {"stage":stage,"chunks":[{"escrow":"escrow","status":"status.json",
            "status_sha256":write(base/"status.json",status)}],"jobs":[job,job.copy()]}


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.base=Path(cls.tmp.name)
        cls.roster,cls.refs=r.public()
        cls.packs,cls.man={},{}
        for stage in ("pilot","confirmation"):
            path=cls.base/stage
            cls.man[stage]=fixture(path,stage,cls.roster,cls.refs)
            cls.packs[stage]=compact(cls.man[stage],stage,8,cls.roster,cls.refs,path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_weighted_fixed_and_every_deletion(self):
        result=r.reduce_stage(self.packs["pilot"],self.refs)
        self.assertNotIn("registered_confirmation",result)
        t=sum(x["owned"] for x in self.refs); first=self.refs[0]["id"]
        def oracle(ids,i):
            n=sum(ref["owned"] for ref in self.refs if ref["id"] in ids)
            a=sum(ref["owned"]*(2 if ref["id"] in r.EXCLUDE else -1 if ref["id"]==first else 0)
                  for ref in self.refs if ref["id"] in ids)
            return float(Fraction(a,2*n)+Fraction(i-4,1024))
        ids={a["id"] for a in self.refs}
        for family, subset, key in (("from_28",ids,"primary_28"),("from_26",ids-r.EXCLUDE,"fixed_26")):
            for row,kept in [(result[key],subset)]+[
                (row,subset-{row["omitted"]}) for row in result["article_omissions"][family]]:
                self.assertEqual(row["seed_differences_nats"],[oracle(kept,i) for i in range(1,9)])
                self.assertEqual(row["owned_targets"],sum(x["owned"] for x in self.refs if x["id"] in kept))
                self.assertAlmostEqual(row["mean_difference_nats"],sum(row["seed_differences_nats"])/8)
        self.assertEqual((t,result["fixed_26"]["owned_targets"]),(118080,115741))
        self.assertGreater(result["primary_28"]["mean_difference_nats"],0)
        self.assertLess(result["fixed_26"]["mean_difference_nats"],0)
        kd=result["primary_28"]["arms"][r.KD]
        self.assertAlmostEqual(kd["ppl_from_mean_seed_nll"],math.exp(4+4.5/8))
        self.assertNotAlmostEqual(kd["ppl_from_mean_seed_nll"],sum(kd["per_seed_ppl"])/8)
        unweighted=(2-.5)/28+(.5/1024)
        self.assertNotAlmostEqual(unweighted,result["primary_28"]["mean_difference_nats"])

    def test_reviewed_inference_and_zero(self):
        calc=r.reviewer_inference(REVIEWER)
        p=copy.deepcopy(self.packs["confirmation"])
        full=r.reduce_stage(p,self.refs,calc)
        self.assertEqual(full["registered_confirmation"]["n"],8)
        self.assertEqual(full["registered_confirmation"]["paired_mean"],full["primary_28"]["mean_difference_nats"])
        self.assertGreater(full["registered_confirmation"]["ci_half_width"],0)
        for pair in p["pairs"]:
            pair["arms"][r.CAND]["article_nll_sums"]=pair["arms"][r.KD]["article_nll_sums"].copy()
        zero=r.reduce_stage(p,self.refs,calc)["registered_confirmation"]
        self.assertEqual(zero["ci95"],[0.,0.])
        self.assertTrue(zero["zero_empirical_sidebar"])
        self.assertEqual(zero["one_interval_claims"]["original_M"],"excludes_benefit_at_least_benchmark")

    def test_roster_and_complete_coverage(self):
        for which in ("missing","wrong_seed","wrong_order","same_init","missing_article","bad_number"):
            p=copy.deepcopy(self.packs["confirmation"]); pair=p["pairs"][0]
            if which=="missing":p["pairs"].pop()
            if which=="wrong_seed":pair["master_seed"]=self.roster["pilot"][0]["master_seed"]
            if which=="wrong_order":pair["arm_order"].reverse()
            if which=="same_init":pair["initialization_sha256"]=p["pairs"][1]["initialization_sha256"]
            if which=="missing_article":pair["arms"][r.KD]["article_nll_sums"].pop()
            if which=="bad_number":pair["arms"][r.KD]["article_nll_sums"][0]=float("nan")
            with self.subTest(which=which),self.assertRaises(ValueError):
                r.validate_pack(p,"confirmation",self.roster,self.refs,8)

    def test_native_mask_context_and_sidecar_digests(self):
        root=self.base/"pilot"/"escrow"/f'seed-{self.roster["pilot"][0]["master_seed"]}'/r.KD
        file=root/"dev-step-0127"/"article-00.json"
        ref=self.refs[0]
        for key,val in (("valid_tokens",1),("owned_key_sha256","0"*64),("attention_execution","packed")):
            row=json.loads(file.read_bytes());row["per_article"][key]=val
            with self.subTest(key=key),self.assertRaises(ValueError):article_value(row,ref)
        with self.assertRaises(ValueError):article_value(json.loads(file.read_bytes()),self.refs[1])
        with self.assertRaises(ValueError):r.known(file,"0"*64)
        raw=file.read_bytes()
        try:
            file.write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError,"File digest differs"):
                compact(self.man["pilot"],"pilot",8,self.roster,self.refs,self.base/"pilot")
        finally:file.write_bytes(raw)

    def test_confirmation_index_and_physical_dose(self):
        stage="confirmation"; directory=self.base/stage
        index=directory/"escrow"/"closing-index.json"
        raw=index.read_bytes()
        try:
            index.write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError,"File digest differs"):
                compact(self.man[stage],stage,8,self.roster,self.refs,directory)
        finally:index.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,"index count differs"):
            compact(self.man[stage],stage,9,self.roster,self.refs,directory)
        for attempts,extra in ((131,4*256),(130,3*319+1),(127,1),(128,253)):
            p=copy.deepcopy(self.packs[stage])
            arm=p["pairs"][0]["arms"][r.KD]
            arm.update(physical_attempts=attempts,physical_training_target_presentations=32976+extra)
            with self.assertRaises(ValueError):r.validate_pack(p,stage,self.roster,self.refs,8)

    def test_unique_physical_jobs(self):
        pilot,confirm=self.packs.values()
        totals=r.resource_ledger([pilot,confirm])
        self.assertEqual(totals["distinct_outer_jobs"],2)
        self.assertEqual(totals["included_outer_wall_s"],1098)
        self.assertEqual(totals["by_stage"]["pilot"]["completed_arm_physical_attempts"],2048)
        for field in ("allocation_id","outer_sha256"):
            changed=copy.deepcopy(confirm);changed["jobs"][0][field]=pilot["jobs"][0][field]
            with self.subTest(field=field),self.assertRaises(ValueError):r.resource_ledger([pilot,changed])

    def test_lock_provenance_and_count(self):
        ids=[p["master_seed"] for p in self.roster["confirmation"][:8]]
        raw=json.dumps(dict(n=8,status="locked_feasible",fixed_before_outcome_unblinding=True,
                            no_pilot_scores_accessed=True,ordered_confirmation_seed_ids=ids)).encode()
        lock=dict(status="confirmation_count_locked",confirmation_n=8,confirmation_seeds=ids,
                  roster_sha256=r.ROSTER,decision_ref="1"*40+":lock.json",decision_sha256=r.sha(raw),
                  count_path=["n"])
        self.assertEqual(r.validate_lock(lock,self.roster),8)
        r.original_decision(lock,raw)
        with self.assertRaises(ValueError):r.original_decision(dict(lock,confirmation_n=9),raw)
        with self.assertRaises(ValueError):r.validate_lock(dict(lock,status="variance_pending"),self.roster)
        with self.assertRaises(ValueError):r.validate_lock(dict(lock,confirmation_seeds=ids[::-1]),self.roster)
        self.assertEqual(r.validate_lock(dict(lock,status="infeasibility_locked",confirmation_n=0,
                                              confirmation_seeds=[]),self.roster),0)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--reviewer-dir",type=Path,default=r.ROOT/"workstreams/reviewer/language_small_effect")
    REVIEWER=ap.parse_args().reviewer_dir
    unittest.main(argv=["test_synthetic"],verbosity=2)
