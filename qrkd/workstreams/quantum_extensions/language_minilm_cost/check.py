"""Verify paper cells and count sparse/full causal entries on the preregistered fit tape."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(HERE.parent/"language_efficiency_cost"))
import account


def blob(rev,path):
    return subprocess.check_output(["git","show",rev+":"+path],cwd=ROOT)


def load_paper_cells(artifacts):
    paper = artifacts/"SRC-001-S1-20261121"
    html = account.checked(paper/"S01.html","adf886aa61e77435d8a3deeca42069572648e592561d4cce267bb9b44d95b57f").decode()
    s02 = account.checked(paper/"S02-index-tables.json","3770d8c4e759c490b1a0a1965f9d9e54b5665ec9d32368f5499e3bd622e058f5")
    table = html.split('<figure id="S4.T3"',1)[1].split("</figure>",1)[0]
    headers, row = re.findall(r"<tr\b[^>]*>(.*?)</tr>",table,flags=re.S)[:2]
    def cells(line):
        return [re.sub(r"<[^>]+>"," ",c).strip() for c in re.findall(r"<td\b[^>]*>(.*?)</td>",line,flags=re.S)]
    assert "WikiText-2" in cells(row)[0]
    first = dict(zip(cells(headers),cells(row),strict=True))
    second = json.loads(s02)["lines"]["421"]
    assert second.startswith("WikiText-2")
    values = {}
    for key in ("KD","QRKD","QRKD-Q"):
        values[key] = (float(re.search(r"\d+\.\d+",first[key]).group()),
                       float(re.search(r"\| "+key+r" (\d+\.\d+)",second).group(1)))
    out = {}
    for index,version in enumerate(("S01_arxiv_v1","S02_indexed_table")):
        a = {k:v[index] for k,v in values.items()}
        a["log_Q_over_KD"] = math.log(a["QRKD-Q"]/a["KD"])
        a["log_full_over_KD"] = math.log(a["QRKD"]/a["KD"])
        a["log_Q_over_full"] = math.log(a["QRKD-Q"]/a["QRKD"])
        out[version] = a
    return out


def run(canonical):
    base = canonical/"artifacts"
    offer = json.loads(blob("19b945a29b4d14c8936d97293eca459d5538d562","handoff/language-minilm-v1/OFFER.json"))
    compiled = json.loads(blob("83cc9c77f198ca66936556c9f41e8066a3106446","handoff/language-utility-v1/runner/compiled-plan.json"))
    spec = json.loads(blob(account.NATIVE,"configs/experiments/base002_registration.json"))
    tokenizer = Tokenizer.from_str(account.checked(base/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json",
                                                  compiled["tokenizer_sha256"]).decode())
    data = account.checked(base/"proto001-wikitext-articles-v2/wikitext2.train.jsonl",compiled["fit_payload_sha256"])
    docs = {}
    for line in data.splitlines():
        row = json.loads(line)
        assert row["split"] == "train" and row["document_id"] not in docs
        words = unicodedata.normalize("NFC",row["text"].replace("\r\n","\n").replace("\r","\n"))
        docs[row["document_id"]] = tokenizer.encode(words,add_special_tokens=False).ids
    batches = account.plan(docs,spec,offer["seed"])
    assert len(batches)==offer["optimizer_updates"] and account.digest(batches)==offer["tape_sha256"]
    assert sum(r["end"]-r["first_owned"] for batch in batches for r in batch)==offer["owned_fit_targets"]
    counters, anchor_counts = Counter(), Counter()
    for batch in batches:
        info = account.relation(batch,docs)
        count = len(info["keys"])
        anchor_counts[count] += 1
        queries = [max(i,j) for i,j in info["pairs"]]
        unique = set(queries)
        contexts = [r["end"]-r["start"] for r in batch]
        counters.update(logical_updates=1, physical_windows=len(batch), context_position_visits=sum(contexts),
                        tapped_anchor_positions=count, query_occurrences=len(queries), unique_query_rows=len(unique),
                        sparse_qk_occurrence_cells=sum(q+1 for q in queries),sparse_unique_qk_cells=sum(q+1 for q in unique),
                        distinct_R1_edges=len({tuple(sorted(edge)) for edge in info["pairs"]}),
                        full_causal_first_window_cells=contexts[0]*(contexts[0]+1)//2,
                        full_causal_all_windows_cells=sum(t*(t+1)//2 for t in contexts),
                        full_bidirectional_first_window_cells=contexts[0]**2,
                        full_bidirectional_all_windows_cells=sum(t*t for t in contexts))
    sha = {}
    for commit,path in (("a90b8f25abc770bf8c0322465a8d6c5356c6e430","workstreams/classical_baselines/language_minilm/PROTOCOL.md"),
                        ("b68f32b3fe547e1a32739555ca4b81fe6b689660","research/protocols/W2-MINILM1-registration.json")):
        sha[commit+":"+path]=hashlib.sha256(blob(commit,path)).hexdigest()
    return dict(offer_commit="19b945a29b4d14c8936d97293eca459d5538d562",registered_hashes=sha,
                primary_table_cells=load_paper_cells(base),source_sha256=account.SOURCES,
                seed=offer["seed"],training_targets=offer["owned_fit_targets"],fit_tape_sha256=account.digest(batches),
                anchor_counts=anchor_counts,training_geometry=counters,
                per_role_logit_scalars_all_qq_kk_vv_with_multiplicity=3*12*counters["sparse_qk_occurrence_cells"],
                two_role_dot_product_macs_with_multiplicity=3*(768+384)*counters["sparse_qk_occurrence_cells"],
                two_role_dot_product_macs_reusing_query=3*(768+384)*counters["sparse_unique_qk_cells"],
                physical_gpu_runs=0,model_score_accesses=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(run(args.canonical.resolve()),indent=2,sort_keys=True))
