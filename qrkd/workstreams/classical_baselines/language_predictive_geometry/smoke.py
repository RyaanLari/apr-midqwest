"""Known answers for JS, tie rules, whole-endpoint null and tied head projection."""
import argparse
from itertools import product
import json
import math
import os
from pathlib import Path

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""

import numpy as np

from geometry import EDGES, NATIVE, PERMUTATIONS, edge_distances_from_logits, exact_tail, hidden_distances, measure, midranks, probability_js


def js_checks():
    p=np.array([[.5,.5],[.75,.25],[.25,.75],[.5,.5]])
    logits=2*np.log(p)
    d=edge_distances_from_logits(logits)
    # The skewed pair's mixture is uniform and both KLs coincide.
    known=.75*math.log(1.5)+.25*math.log(.5)
    assert abs(d[EDGES.index((1,2))]-known)<1e-15
    assert d[EDGES.index((0,3))]==0
    assert np.allclose(d,probability_js(logits),rtol=0,atol=1e-15)
    shifted=logits+np.array([2,-5,12,1024])[:,None]
    assert np.max(abs(edge_distances_from_logits(shifted)-d))<2e-14
    extreme=np.array([[1e4,-1e4],[-1e4,1e4],[1e4,-1e4],[-1e4,1e4]])
    assert abs(edge_distances_from_logits(extreme)[0]-math.log(2))<1e-15
    return dict(known_nats=known,result_nats=d.tolist(),near_disjoint_nats=math.log(2))


def permutation_checks():
    assert midranks([3,4,3,1]).tolist()==[2.5,4.,2.5,1.]
    assert midranks([0,.7e-12,1.4e-12,4]).tolist()==[1.5,1.5,3.,4.]
    supports=[[-1.,.125,.9],[.2,.2,-.7],[.1,.8,-.9,.03]]
    all_sums=[sum(p) for p in product(*supports)]
    observed=.23
    cases={}
    for sided in (False,True):
        truth=sum((abs(x)>=abs(observed)-1e-12 if sided else x>=observed-1e-12) for x in all_sums)
        got=exact_tail(supports,observed,sided)
        assert got["tail_count"]==truth and got["total_endpoint_permutations"]==len(all_sums)
        cases["two_sided" if sided else "upper"]={**got,"explicit_enumeration":truth}
    soft=np.arange(6,dtype=float)
    same={"native_r1":soft,"row_l2_r1":soft[::-1],"hidden_cosine":soft}
    result=measure([(i,same,soft) for i in range(6)])
    reference=result["all_unique_edges"]["summary"]
    assert reference["native_r1"]["mean_rho"]==1 and reference["row_l2_r1"]["mean_rho"]==-1
    assert reference["native_r1"]["tail_count"]==1 and reference["native_r1"]["total_endpoint_permutations"]==24**6
    # Lexicographic edge reversal takes a triangle to a star; no vertex permutation does so.
    assert reference["paired_row_l2_minus_native"]["tail_count"]==1
    d=result["native_duplicate_occurrences"]["correlations"][0]
    assert tuple(map(tuple,result["native_duplicate_occurrences"]["edge_occurrences"]))==NATIVE
    assert d["js_ranks"]==[1.5,3,1.5,4]
    # Three equal distances form a path for some labelings but never a constant six-edge view.
    unusual=np.array([0,1,2,0,3,0],dtype=float)
    result=measure([(10,same,unusual)])
    out=result["native_duplicate_occurrences"]["summary"]
    assert out["native_r1"]["mean_rho"] is None
    # Reorder the same values so the observed repeated layout stays nonconstant.
    usual=np.array([0,0,2,1,3,0],dtype=float)
    result=measure([(10,same,usual)])
    size=result["native_duplicate_occurrences"]["summary"]["native_r1"]["support_counts"]
    assert size[0]<len(PERMUTATIONS)
    return dict(brute_cases=cases,unique_six_window_null_cardinality=reference["native_r1"]["total_endpoint_permutations"],
                native_perfect_tail=reference["native_r1"]["tail_count"],
                paired_max_abs_tail=reference["paired_row_l2_minus_native"]["tail_count"],
                duplicate_js_ranks=d["js_ranks"],duplicate_conditional_permutation_support=size,
                undefined_constant_layout_refused=True)


def head_checks():
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(104729)
    cfg=GPT2Config(vocab_size=37,n_embd=32,n_head=4,n_layer=1,n_positions=12,use_cache=False)
    model=GPT2LMHeadModel(cfg).requires_grad_(False).eval()
    positions=torch.tensor([1,3,5,7])
    ids=torch.tensor([[3,1,7,6,5,3,2,4,5]])
    mask=torch.ones_like(ids)
    with torch.inference_mode():
        full=model(ids,attention_mask=mask,return_dict=True).logits[0,positions]
        hidden=model.transformer(ids,attention_mask=mask,return_dict=True).last_hidden_state[0,positions]
        projected=torch.nn.functional.linear(hidden,model.transformer.wte.weight)
    assert model.lm_head.bias is None and model.lm_head.weight is model.transformer.wte.weight
    assert not torch.cuda.is_initialized()
    err=float((full-projected).abs().max())
    assert err<=1e-7
    return dict(toy_logits_max_abs_vs_native_selected=err,students_loaded=0,authentic_models_opened=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    rng=np.random.default_rng(104729)
    geometry,check=hidden_distances(rng.normal(size=(4,768)),verify=True)
    assert all(p["dense_fidelity_error"]<=1e-12 for p in check.values())
    r=dict(js=js_checks(),permutations=permutation_checks(),toy_tied_head=head_checks(),dense_check=check,
           teacher_checkpoint_paths_opened=0,real_teacher_next_token_distances_opened=0)
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print("Synthetic JS, exact endpoint-null, dense R1 and tied-head checks passed.")


if __name__=="__main__":
    main()
