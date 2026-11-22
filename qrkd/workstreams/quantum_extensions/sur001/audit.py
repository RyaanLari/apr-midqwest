"""Read-only artifact accession for signed choices, cohort identities and oracle budgets."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(p):
    return json.loads(p.read_text())


def check(out,banks):
    counts={"fit":0,"validation":0,"late":0}
    budget=[0,0]
    raw=set()
    for b,dirname in (("mnist","BANK-001-B1-MNIST-20261122"),("wiki","BANK-001-B1-WIKITEXT-20261122-R2")):
        manifest=read(banks/dirname/"manifest.json")
        membership={}
        for c,r in manifest["cohorts"].items():
            allrows=read(banks/dirname/r["rows"])
            membership[c]={v["key"]:v["group_id"] for v in allrows}
        groups=[set(z.values()) for z in membership.values()]
        assert not any(groups[i]&groups[j] for i in range(3) for j in range(i))
        for target in ("S01-F1","EXT-YZ3-F-v1"):
            for role in ("teacher","student"):
                p=out/"fit"/f"{b}-{target}-{role}"
                receipt=read(p/"receipt.json")
                assert receipt["step"]==0 and not receipt["dirty"]
                tranches=[]
                for stage in ("base","refresh"):
                    z=receipt["stages"][stage]
                    tranches.append({membership["fit"][k] for k in z["new_row_ids"]})
                    assert len(z["new_landmarks"])==8 and set(z["new_landmarks"])<=set(z["new_row_ids"])
                    with np.load(p/f"targets-{stage}.npz") as targets:
                        assert targets["values"].shape==(128,) and targets["grad_left"].shape==targets["grad_right"].shape
                        assert np.any(targets["grad_left"]) and np.isfinite(targets["grad_right"]).all()
                    assert z["methods"]["MLP-V"]["oracle_pair_vjps"]==0 and z["methods"]["MLP-VG"]["oracle_pair_vjps"]==128
                    budget[0]+=z["physical_shared_label_acquisition"]["pair_values"]
                    budget[1]+=z["physical_shared_label_acquisition"]["pair_vjps"]
                assert not tranches[0]&tranches[1]
            for c in counts:
                for file in sorted((out/c).glob(f"{b}-{target}-*.json")):
                    z=read(file)
                    counts[c]+=1
                    assert not z["dirty"]
                    assert set(z["keys"])<=set(membership[c])
                    assert len(z["pairs"])==64 and len(z["records"])==11
                    raw.add(z["code_commit"])
    d=read(out/"decision.json")
    for file,h in d["inputs"].items():
        assert file.startswith("validation/")
        assert hashlib.sha256((out/file).read_bytes()).hexdigest()==h
    digest=hashlib.sha256((out/"decision.json").read_bytes()).hexdigest()
    assert read(out/"late-access.json")["decision_sha256"]==digest
    assert counts=={"fit":4,"validation":8,"late":12} and budget==[2048,2048]
    assert read(out/"ledger.json")["counts"]["fit_label_values"]==budget[0]
    print(counts,budget,sorted(raw),digest)


if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
