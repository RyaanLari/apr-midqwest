"""One-thread synthetic derivative and immutable first-anchor receipt checks."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

for key in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import torch
import torch.nn.functional as F

from calibration import _anchor, fit_coefficient, geometry_from_gradients
from run import load_native, write


def synthetic_weights():
    sparse_sq = [1,4,9,16]
    covered_sq = [4,1,.5625,36]
    rows = [{"anchor_index":i, "sparse_sq":s, "covered_sq":c}
            for i,(s,c) in enumerate(zip(sparse_sq,covered_sq))]
    result = fit_coefficient(rows)
    expected = math.sqrt(16*41.5625/30)
    assert abs(result["lambda_sparse"]-expected)<1e-14
    assert result["matched_sparse_to_covered_norm_at_each_anchor"] != [1]*4
    broken = [rows[:-1], rows[::-1], *[[dict(rows[0],sparse_sq=v), *rows[1:]] for v in (0,-1,math.nan,math.inf)]]
    for bad in broken:
        try:
            fit_coefficient(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid calibration accepted.")
    g = geometry_from_gradients([torch.tensor([1.,-3.]),None], [torch.tensor([-2.,1.]),torch.tensor([4.])],
                                [None,torch.tensor([-5.])])
    assert [g[k] for k in ("ordinary_sq","sparse_sq","covered_sq","dot_ordinary_sparse","dot_ordinary_covered",
                           "dot_sparse_covered")] == [10.,21.,25.,-5.,0.,-20.]
    return {**result,"independent_closed_form":expected,"rejected_invalid_probes":len(broken),"signed_block_gram":g}


class Toy(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embedding = torch.nn.Embedding(37,width)
        self.lm_head = torch.nn.Linear(width,37,bias=False)


def toy_derivative(native):
    from qrkd.language_training import Window
    torch.manual_seed(342991)
    s = Toy(96).train()
    t = Toy(160).eval().requires_grad_(False)
    params = tuple(s.parameters())
    # Some token IDs occur in different rows, allowing signed cancellation on a shared parameter.
    batches = [Window("synthetic"+str(j),0,0,first,ids) for j,(first,ids) in enumerate((
        (1,(4,2,9,15,3,10,6,2)),(2,(9,4,17,2)),(1,(10,3,4,9)),(2,(7,11,10))))]
    explicit_edges = [((1,2),(2,5),(1,2),(5,6)),((1,2),(1,2)),((0,1),(1,2),(0,1)),()]
    actor = SimpleNamespace(collate=native.collate, _hidden=lambda model,ids,_:model.embedding(ids),
                            _eligible_positions=native._eligible_positions, _autocast=native._autocast,
                            _semantic_terms=native._semantic_terms, tiled_token_sums=native.tiled_token_sums)
    trial = SimpleNamespace(family="trig_r1",scale=1,temperature=2,beta=.5)
    measured = _anchor(actor,t,s,batches,{"n_qubits":4,"head_tile_tokens":3},{"huber_delta":1},trial,0,params,None)
    assert [r["count"] for r in measured["rows"]] == [4,2,3,0]
    losses = []
    base = torch.zeros(())
    for window,edges in zip(batches,explicit_edges):
        ids = torch.tensor(window.ids)
        hs, ht = s.embedding(ids), t.embedding(ids)
        pred = slice(window.first_target-1,-1)
        ls,lt = s.lm_head(hs[pred]),t.lm_head(ht[pred])
        ce = -ls.log_softmax(1).gather(1,ids[window.first_target:,None]).sum()
        us,ut = (ls/2).log_softmax(1),(lt/2).log_softmax(1)
        kl = 4*(ut.exp()*(ut-us)).sum()
        base = base + (ce+kl)*.5
        def angles(hidden):
            parts = torch.chunk(hidden,32,dim=1)
            return torch.stack([sum(parts[b].mean(1) for b in range(q,32,4))/math.sqrt(32) for q in range(4)],1)
        sa,ta = angles(hs),angles(ht)
        def kernel(x,i,j):
            return ((.5*(x[i]-x[j])).cos()**2).prod()
        losses.append([.5*(kernel(sa,i,j)-kernel(ta,i,j))**2 for i,j in edges])
    objectives = [base/sum(w.owned for w in batches),sum(losses[0])/4,sum(sum(ls) for ls in losses)/9]
    gradients = [torch.autograd.grad(obj,params,allow_unused=True,retain_graph=j!=2) for j,obj in enumerate(objectives)]
    vecs = [torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for p,g in zip(params,gs)]).double()
            for gs in gradients]
    fields = ("ordinary_sq","sparse_sq","covered_sq","dot_ordinary_sparse","dot_ordinary_covered","dot_sparse_covered",
              "cos_ordinary_sparse","cos_ordinary_covered","cos_sparse_covered","ordinary_loss","sparse_huber","covered_huber")
    pairs = ((0,1),(0,2),(1,2))
    expected = ([float(v@v) for v in vecs] + [float(vecs[i]@vecs[j]) for i,j in pairs] +
                [float(F.cosine_similarity(vecs[i],vecs[j],dim=0)) for i,j in pairs] +
                [float(obj.detach()) for obj in objectives])
    errors = {k:abs(measured[k]-v) for k,v in zip(fields,expected)}
    for k,v in zip(fields,expected):
        assert abs(measured[k]-v) <= 2e-6*max(abs(v),1e-3), (k,measured[k],v)
    assert all(p.grad is None for p in (*s.parameters(), *t.parameters()))
    return {"parameter_tensors":[list(p.shape) for p in params], "edge_counts":[4,2,3,0],
            "precision":"float32 forwards and full-parameter reverse", "independent_errors":errors,
            "registered_comparison":"2e-6 * max(abs(independent reference),1e-3)",
            "values":{k:measured[k] for k in fields},"teacher_gradient_buffers":0,"optimizer_updates":0}


def one_anchor(receipt):
    source = receipt.read_bytes()
    assert sha256(source).hexdigest()=="100017c69f1ed2043aa1c4f8cc4ca34c2396fd4b258c3bc25d800ddbe628c070"
    raw = json.loads(source)["fit_only"]
    r = raw["same_batch_effective_strength"]
    c,s = (r[k]/4 for k in ("covered_lambda4_relation_norm","sparse_lambda4_relation_norm"))
    ratio = c/s
    assert abs(ratio-r["covered_to_sparse_ratio"])<1e-14
    assert raw["owned_targets"]==319 and raw["edge_total"]==16 and raw["native_model_parameters"]==30339456
    return {"source_sha256":sha256(source).hexdigest(),"ordinary_norm":r["ordinary_kd_norm"],
            "unweighted_sparse_norm":s,"unweighted_covered_norm":c,"cos_sparse_covered":r["covered_sparse_cos"],
            "cos_covered_ordinary":r["covered_kd_cos"],"cos_sparse_ordinary":r["sparse_kd_cos"],
            "single_anchor_exact_match_only":4*ratio,"forwards_in_this_replay":0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root",type=Path,required=True)
    parser.add_argument("--one-anchor",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    import psutil
    process = psutil.Process()
    if 6 in process.cpu_affinity():
        process.cpu_affinity([6])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, native = load_native(args.native_root.resolve())
    assert not args.output.exists()
    results = {"torch":torch.__version__, "threads":torch.get_num_threads(), "cuda_initialized":torch.cuda.is_initialized(),
               "synthetic_strength":synthetic_weights(),"unequal_counts_native_derivative":toy_derivative(native),
               "prior_real_cpu_anchor":one_anchor(args.one_anchor)}
    write(args.output, results)


if __name__ == "__main__":
    main()
