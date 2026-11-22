"""Verify the deployed surrogate on each method's own final network and the sealed fit-lane probes."""
import argparse
import time
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import run_surrogate_trials as rt
from qrkd import surrogates as sur


def main():
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("raw",type=Path)
    args=p.parse_args()
    rt.PROCESS.cpu_affinity([rt.CFG["compute_cpu"]])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    work=rt.Study(args.canonical,args.raw,training=True)
    rows=[]
    for cond,arms in rt.CFG["arms"].items():
        for seed in rt.CFG["seeds"]:
            for arm in arms:
                if arm in ("KD","TRIG","COS"):continue
                model=rt.st.model_for(cond=="wide_switch",rt.streams(seed,"init"))
                prefix=f"{cond}.{seed}.{arm}"
                rec=rt.read(args.raw/(prefix+".json"))
                path=args.raw/"states"/(prefix+".final.pt")
                assert rt.sha(path)==rec["checkpoint_sha256"]
                model.load_state_dict(torch.load(path,weights_only=True))
                assert rt.model_digest(model)==rec["final_state"]
                model.eval()
                if arm=="ONLINE16":
                    f=args.raw/"states"/(prefix+".refresh96.pt")
                    assert rt.sha(f)==rec["refresh"][-1]["map_sha"]
                    state=torch.load(f,weights_only=True)
                    maps={r:sur.Surrogate("NY",sur.STRONG,**z).requires_grad_(False) for r,z in state.items()}
                else:
                    maps=work.maps[arm]
                probe=work.probe(model,128,"deployed_maps",{"STRUCT":work.maps["STRUCT"],arm:maps})
                for view,values in probe["views"].items():
                    rows.append({"condition":cond,"seed":seed,"arm":arm,"view":view,"model":rec["final_state"],
                                 "diagnostic":values[arm]})
    rt.save(args.raw/"terminal_diagnostics.json",{"identity":rt.identity(),"measurements":rows,
            "wall":time.perf_counter()-start,"source_ids_sha256":rt.objhash(work.cohorts["probes"])})


if __name__=="__main__":
    main()
