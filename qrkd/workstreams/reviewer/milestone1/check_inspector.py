"""Exercise the accept/reject paths in memory, with historical data used only as a fixture."""
import copy
import json
from pathlib import Path
import sys

from inspect_bundle import HERE, json_bytes, require, summary, verify_native
from inspect_fallback import DEVICE, check_progress

def test(laptop):
    ref = json_bytes((HERE / "input_reference.json").read_bytes())
    successes = []
    expected_failures = []

    def rejects(name, fn):
        try:
            fn()
        except (ValueError, KeyError):
            expected_failures.append(name)
        else:
            raise AssertionError("should refuse " + name)

    synthetic = {}
    for seed in (104729,104759):
        job = f"trial__development__dense_fidelity_r1__s0__{seed}"
        folder = laptop / "language-c01/trial" / job
        orig = json_bytes((folder/"receipt.json").read_bytes())
        ident = json_bytes((folder/"setup.json").read_bytes())["identity"]
        stream = [json_bytes(raw) for raw in (folder/"progress.jsonl").read_bytes().splitlines()]
        rejects("historical dense cannot count as trig " + str(seed), lambda:verify_native(orig,ident,ref,device=DEVICE))
        check_progress(orig, stream, ref["schedules"][str(seed)])
        successes.append("historical 127-event weighted objective " + str(seed))
        for family, slot, weight in (("ordinary_kd",3,0.),("trig_r1",0,.025)):
            r, i = copy.deepcopy(orig), copy.deepcopy(ident)
            for trial in (r["trial"], i["trial"]):
                trial.update(family=family,slot=slot,relation_coefficient=weight)
            r["job_id"] = i["job_id"] = f"synthetic-{family}-{seed}"
            if family == "ordinary_kd":
                for doc in r["development"]["documents"]:
                    doc["nll_sum"] += .02 * doc["owned_targets"]
                d = r["development"]
                d["total_nll"] += .02 * d["valid_tokens"]
                d["mean_nll"] += .02
                import math
                d["perplexity"] = math.exp(d["mean_nll"])
            row = verify_native(r, i, ref, device=DEVICE)
            synthetic[seed,family] = row
    result = summary(synthetic)
    require(all(abs(v["trig_minus_kd_nll"] + .02) < 1e-12 for v in result["paired"]), "effect orientation")
    successes.append("two signed synthetic contrasts, positive ordinary-minus-trig")
    for name, section, key, value in (
        ("wrong slot", "trial","slot",3), ("wrong objective weight","trial","relation_coefficient",.1),
        ("wrong temperature","trial","temperature",4), ("wrong output-KD fraction","trial","beta",.25),
        ("wrong denominator","development","valid_tokens",129275), ("wrong ownership","development","owned_key_sha256","1"*64),
        ("wrong NLL","development","mean_nll",6.), ("wrong PPL","development","perplexity",1.)):
        altered = copy.deepcopy(r)
        altered[section][key] = value
        rejects(name, lambda: verify_native(altered, i, ref, device=DEVICE))
    for name, key, value in (("wrong source teacher","teacher_tensor_sha256","0"*64),("wrong fit tape","schedule_sha256","0"*64),("wrong device","gpu","NVIDIA GeForce RTX 4070 Laptop GPU")):
        altered = copy.deepcopy(i)
        altered[key] = value
        rejects(name, lambda: verify_native(r, altered, ref, device=DEVICE))
    wrong = copy.deepcopy(synthetic)
    wrong[104759,"trig_r1"]["init"] = "0"*64
    rejects("mismatched initialization",lambda:summary(wrong))
    wrong = copy.deepcopy(synthetic)
    wrong[104759,"trig_r1"]["gpu"] = "NVIDIA GeForce RTX 4080"
    rejects("mixed devices",lambda:summary(wrong))
    rejects("duplicate JSON keys",lambda:json_bytes('{"NLL":0,"NLL":1}'))
    return {"scope":"Historical receipts and in-memory dimensional mutations only; no new student results.",
            "accepted_known_answers":successes,"rejected_mutations":expected_failures}

if __name__ == "__main__":
    print(json.dumps(test(Path(sys.argv[1])),indent=2))
