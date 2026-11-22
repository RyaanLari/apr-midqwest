"""Compare a heterogeneous logical batch with a direct masked HF head update."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_language_training_segment import config, models, torch
if torch is not None:
    from qrkd.language_training import Window, collate, train_step

METRICS = {}


@unittest.skipIf(torch is None, "Requires optional campaign torch and transformers")
class MicrobatchTest(unittest.TestCase):
    def test_unbalanced_global_denominator_and_relational_microbatch(self):
        torch.set_num_threads(1)
        cfg = config(dropout=0)
        windows = [Window("long",0,0,1,(5,2,8,0,3,4,9)), Window("overlap",0,4,6,(1,5,7,0))]
        target_rows = ((0,0,2),(0,1,8),(0,2,0),(0,3,3),(0,4,4),(0,5,9),(1,1,7),(1,2,0))
        # Build a literal full-vocabulary reference without calling the training loss functions.
        teacher, student = models(cfg)
        ids, att, _ = collate(windows, 0, torch.device("cpu"))
        with torch.no_grad():
            t_logits = teacher(ids, attention_mask=att, use_cache=False).logits
        s_logits = student(ids, attention_mask=att, use_cache=False).logits
        t_log = torch.stack([t_logits[b,i] for b,i,_ in target_rows]).div(cfg.temperature).log_softmax(-1)
        s = torch.stack([s_logits[b,i] for b,i,_ in target_rows])
        labels = torch.tensor([y for _,_,y in target_rows])
        ce = torch.nn.functional.cross_entropy(s, labels, reduction="sum")
        kd = cfg.temperature**2 * (t_log.exp() * (t_log - (s/cfg.temperature).log_softmax(-1))).sum()
        objective = (cfg.ce_weight*ce + cfg.kd_weight*kd) / len(target_rows)
        opt = torch.optim.SGD(student.parameters(), lr=0.05)
        objective.backward()
        opt.step()
        reference = {n:p.detach().clone() for n,p in student.named_parameters()}
        result = {}
        for micro in (1, 2):
            local = replace(cfg, microbatch_rows=micro, distance_weight=0, angle_weight=0, qrkd_weight=0)
            t, s = models(local)
            opt = torch.optim.SGD(s.parameters(), lr=0.05)
            record = train_step(t,s,opt,torch.amp.GradScaler("cuda",enabled=False),windows,local,0)
            maxerr = max(float((p-reference[n]).abs().max().detach()) for n,p in s.named_parameters())
            self.assertEqual(record["valid_targets"], len(target_rows))
            self.assertAlmostEqual(record["ce_sum"], float(ce.detach()), delta=3e-5)
            self.assertAlmostEqual(record["kd_sum"], float(kd.detach()), delta=3e-5)
            self.assertLess(maxerr, 2e-6)
            result[str(micro)] = {"ce_sum":record["ce_sum"],"kd_sum":record["kd_sum"],"max_parameter_error":maxerr}
        evaluated = []
        for micro in (1,2):
            local = replace(cfg, microbatch_rows=micro)
            t,s = models(local)
            opt = torch.optim.SGD(s.parameters(), lr=0.05)
            record = train_step(t,s,opt,torch.amp.GradScaler("cuda",enabled=False),windows,local,0)
            evaluated.append((record, dict(s.named_parameters())))
        self.assertEqual(evaluated[0][0]["semantic_plan"], evaluated[1][0]["semantic_plan"])
        allterm = max(float((p-evaluated[1][1][n]).abs().max().detach()) for n,p in evaluated[0][1].items())
        self.assertLess(allterm, 2e-6)
        METRICS.update(valid_targets=len(target_rows), per_row_counts=[6,2], dense_ce_sum=float(ce.detach()),
                       dense_kd_sum=float(kd.detach()), microbatch_checks=result,
                       all_terms_max_parameter_difference=allterm, identical_semantic_plan=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--new-output", type=Path, required=True)
    args = cli.parse_args()
    args.new_output.mkdir(parents=True, exist_ok=False)
    if torch is not None:
        torch.set_num_interop_threads(1)
        import psutil
        p = psutil.Process()
        if 3 in p.cpu_affinity():
            p.cpu_affinity([3])
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MicrobatchTest)
    results = unittest.TextTestRunner(verbosity=2).run(suite)
    (args.new_output/"microbatch.json").write_text(json.dumps(METRICS,indent=2)+"\n",encoding="utf-8")
    sys.exit(0 if results.wasSuccessful() and not results.skipped else 1)
