"""Post-freeze accession of prior work, separate from the independent oracle."""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import check
import psutil
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import mps


def audit_timings(directory):
    manifest = json.loads((ROOT/"research/evidence/TN-004-B1.json").read_text())
    cells = [k for k in manifest["files"] if k.startswith("cells/")]
    winners = {}
    for name in cells:
        data = (directory/name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == manifest["files"][name]["sha256"]
        o = json.loads(data)["observation"]
        seconds = statistics.median(statistics.median(v["combined_s"] for v in block) for block in o["warm"])
        winners.setdefault((o["mode"],o["n"]), {})[o["method"]] = seconds
    rows = []
    with (ROOT/"workstreams/tensor_networks/tn004/winners.csv").open() as stream:
        for row in csv.DictReader(stream):
            t = winners[(row["mode"],int(row["n"]))]
            ordered = sorted(t,key=t.get)
            ties = sorted(k for k in ordered[1:] if t[k] <= 1.1*t[ordered[0]])
            assert ordered[0] == row["warm_winner"] and ",".join(ties) == row["within_10_percent"]
            rows.append(dict(n=int(row["n"]),kind=row["mode"],winner=ordered[0],within_10_percent=ties,
                             combined_median_seconds=t))
    assert len(cells) == 39 and len(rows) == 15
    return rows


def models():
    rng = torch.Generator().manual_seed(68407)
    pairs = torch.tensor([[0,1],[2,1],[3,3],[0,1],[1,0],[3,0]])
    weights = torch.randn(len(pairs),generator=rng)
    rows = []
    for n in (1,3,6,16):
        x = torch.randn(4,3*n,generator=rng).requires_grad_()
        for kind in ("f1","f2","p1"):
            expected = check.specialized(x[pairs[:,0]],x[pairs[:,1]],n,kind)
            grad, = torch.autograd.grad(expected @ weights,x)
            spec = mps.KernelSpec(n, 2 if kind == "f2" else 1,"first_wire_hs" if kind == "p1" else "fidelity")
            for execution in (mps.BACKEND,mps.FULL_BACKEND):
                out = mps.pair_values(x,pairs,spec,execution)
                actual_grad, = torch.autograd.grad(out.values @ weights,x)
                err = float((expected.detach()-out.values.detach()).abs().max())
                ve = float((actual_grad-grad).abs().max())
                assert err < 1e-10 and ve < 1e-10
                rows.append(dict(n=n, kind=kind, mode=execution,value_error=err, raw_vjp_error=ve,
                                 allocated_bonds=out.metadata["allocated_internal_bonds"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    process=psutil.Process()
    process.cpu_affinity([max(process.cpu_affinity())])
    result=dict(protocol="REV-001-V1/post-freeze accession",code_commit=check.git("rev-parse","HEAD"),
                dirty=check.git("status","--porcelain"),cell_directory=str(args.source),
                physical_cpu_affinity=process.cpu_affinity(),torch=torch.__version__,
                mps=models(),verified_TN004_cells=39,winners=audit_timings(args.source))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(args.out,len(result["mps"]),len(result["winners"]))
