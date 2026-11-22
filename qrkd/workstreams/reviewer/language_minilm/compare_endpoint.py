"""Score the predeclared MiniLM contrasts from sealed article totals; no model execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"language_efficiency"))
from utility_reader import CUSTODY,SENSITIVITY,blob,contrast,digest

UTILITY = "d2a5c13f1f852c4aaaa4e29c7716be982e1c562b"
BASE_PATH = "handoff/language-utility-v1/peer/trials"


def totals(endpoint, population):
    assert endpoint["step"] == 127 and endpoint["owned_targets"] == 118080
    names = [r["document_id"] for r in population["cases"]]
    counts = {r["document_id"]:r["owned_targets"] for r in population["cases"]}
    assert [v["article_id"] for v in endpoint["articles"]] == names
    values = {}
    for k, row in zip(names,endpoint["articles"],strict=True):
        detail = row["per_article"]
        assert row["dev_ids_sha256"] == population["ordered_owner_keys_sha256"]
        assert detail["owned_key_sha256"] == digest([[k,j] for j in range(1,counts[k]+1)])
        assert detail["valid_tokens"] == counts[k] and detail["nll_precision"] == "float64"
        assert len(detail["documents"]) == 1 and detail["documents"][0]["id"] == k
        v = detail["documents"][0]["nll_sum"]
        assert v >= 0 and math.isclose(v,detail["total_nll"],rel_tol=1e-12)
        assert math.isclose(v/counts[k],detail["mean_nll"],rel_tol=1e-12)
        values[k] = v
    assert sum(counts.values()) == 118080
    mu = math.fsum(values.values())/118080
    assert math.isclose(mu,endpoint["mean_nll"],rel_tol=1e-12)
    assert math.isclose(math.exp(mu),endpoint["perplexity"],rel_tol=1e-12)
    return values


def compare(endpoint):
    custody = json.loads(blob(CUSTODY))
    sensitivity = json.loads(blob(SENSITIVITY))
    published = {arm:json.loads(subprocess.check_output(["git","show",
                 f"{UTILITY}:{BASE_PATH}/{arm}/endpoint-0127.json"]))
                 for arm in ("ordinary_kd","registered_trig_r1","candidate_trig_r1")}
    table = {arm:totals(value,custody) for arm,value in published.items()}
    table["minilm"] = totals(endpoint,custody)
    counts = {r["document_id"]:r["owned_targets"] for r in custody["cases"]}
    pairs = [("minilm","candidate_trig_r1"),("minilm","ordinary_kd"),("candidate_trig_r1","ordinary_kd")]
    output = {}
    for arm,base in pairs:
        key = f"{arm} minus {base}"
        output[key] = {"primary_population":contrast(list(counts),counts,table[arm],table[base]),
                       "span_sensitivity":contrast(sensitivity["ordered_sensitivity_ids"],counts,
                                                   table[arm],table[base],False)}
    arm_means = {arm:math.fsum(row.values())/118080 for arm,row in table.items()}
    return {"seed":209837,"utility_ref":UTILITY,"arm_means":arm_means,"contrasts":output,
            "registered_r1_minus_kd_context":arm_means["registered_trig_r1"]-arm_means["ordinary_kd"]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("new_endpoint",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    raw=args.new_endpoint.read_bytes()
    answer=compare(json.loads(raw))
    answer["endpoint_sha256"]=hashlib.sha256(raw).hexdigest()
    args.output.write_bytes((json.dumps(answer,indent=2,allow_nan=False)+"\n").encode())
