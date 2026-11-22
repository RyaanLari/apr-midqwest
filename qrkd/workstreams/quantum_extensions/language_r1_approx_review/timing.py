"""Paired warm, same-geometry CPU component timing. No model or optimizer."""
import argparse
import json
import statistics
from time import perf_counter_ns

import review
import torch


def bench(raw):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    review.psutil.Process().cpu_affinity([1])
    review.archive(raw)
    data=[]
    for name in review.CASES:
        (s,t),_=review.dataset(raw,name)
        data.append((torch.from_numpy(s).float().requires_grad_(),torch.from_numpy(t).float().requires_grad_()))
    edge=torch.tensor(review.EDGES,dtype=torch.long)
    left,right=edge.T.unbind()
    def term(raw,gaussian):
        # Identical contiguous-bin and pair plan through delta. Native difference-before-wire-sum order.
        z=raw.reshape(4,32,-1).mean(-1)*(32**-.5)
        d=(z.index_select(0,left)-z.index_select(0,right)).reshape(4,8,4).sum(1)
        if gaussian:
            return (-.25*d.square().sum(1)).exp()
        return (.5*d).cos().square().prod(1)
    def call(i,gaussian):
        s,t=data[i%3]
        p=term(s,gaussian)
        target=term(t.detach(),gaussian)
        loss=review.LAMBDA*torch.nn.functional.huber_loss(p,target,delta=1.,reduction="mean")
        grad, = torch.autograd.grad(loss,s)
        return loss.detach(),grad
    # Preflight compares the full operational path, including native teacher detachment, to independent results.
    for i,name in enumerate(review.CASES):
        (s,t),_=review.dataset(raw,name)
        rec=json.loads((raw/(name+".json")).read_bytes())["metrics"]
        pair=[call(i,m) for m in (False,True)]
        sums=rec["ordered_loss_terms"]
        assert abs(float(pair[0][0])-sums["reference_huber"])<2e-9
        assert abs(float(pair[1][0])-sums["candidate_huber"])<2e-9
        diff=float((pair[0][1]-pair[1][1]).double().norm()/pair[0][1].double().norm())
        assert abs(diff-rec["weighted_full_raw_student_gradient"]["relative_difference_l2"])<3e-4
    for i in range(12):
        for m in (False,True):
            call(i,m)
    blocks=[]
    calls=48
    for k in range(10):
        row={}
        order=(False,True) if k%2==0 else (True,False)
        for m in order:
            begin=perf_counter_ns()
            for i in range(calls):
                call(i,m)
            row["gaussian_us" if m else "exact_us"]=(perf_counter_ns()-begin)/1000/calls
        blocks.append(row)
    ratios=[r["exact_us"]/r["gaussian_us"] for r in blocks]
    return dict(scope="raw teacher/student to weighted mean Huber and student raw VJP, 4 retained pair occurrences; index tensor and raw tensors resident",
                device="CPU",torch=str(torch.__version__),threads=torch.get_num_threads(),
                affinity=review.psutil.Process().cpu_affinity(),calls_per_block=calls,alternating_paired_blocks=blocks,
                median_us={m:statistics.median(r[m] for r in blocks) for m in blocks[0]},
                paired_exact_over_gaussian_ratio_median=statistics.median(ratios),
                paired_ratio_range=[min(ratios),max(ratios)],gaussian_faster_blocks=sum(q>1 for q in ratios),
                model_calls=0,optimizer_updates=0)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=review.Path)
    print(json.dumps(bench(p.parse_args().raw),indent=2,sort_keys=True))
