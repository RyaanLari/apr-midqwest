"""Independent, one-thread gate and bit-history implementations for REV-001."""
import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import torch
import psutil

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)


def gate_features(x, n, rounds, *, final=True, reverse=False):
    """Apply raw angles in time order, MSB = wire 0, with full CNOT gates."""
    pairs, width = x.shape
    indices = torch.arange(2**n)
    state = torch.zeros(pairs, 2**n)
    state[:, 0] = 1
    for rep in range(rounds):
        for j in range(width):
            wire = j % n
            v = state.reshape(pairs, 2**wire, 2, 2**(n-wire-1))
            top, bottom = v.unbind(2)
            c = torch.cos(x[:, j]/2)[:, None, None]
            s = torch.sin(x[:, j]/2)[:, None, None]
            state = torch.stack((c*top-s*bottom, s*top+c*bottom), dim=2).reshape(pairs, -1)
        if final or rep < rounds-1:
            chain = range(n-2, -1, -1) if reverse else range(n-1)
            for wire in chain:
                control = (indices >> (n-wire-1)) & 1
                state = state[:, indices ^ (control << (n-wire-2))]
    return state


def dense(x, y, n, kind, *, final=True, reverse=False):
    r = 2 if kind == "f2" else 1
    a, b = (gate_features(z, n, r, final=final, reverse=reverse) for z in (x, y))
    if kind == "p1":
        a, b = (v.reshape(len(v), 2, -1) for v in (a, b))
        return ((a @ a.transpose(1, 2)) * (b @ b.transpose(1, 2))).sum((1, 2))
    return (a*b).sum(1).square()


def specialized(x, y, n, kind):
    u, v = (z.reshape(len(z), -1, n).sum(1) for z in (x, y))
    if kind == "f1":
        return torch.cos((u-v)/2).square().prod(1)
    if kind == "p1":
        def bloch_x(z):
            return z[:, 0].sin() * (z[:, 1].sin() if n > 1 else 1)
        return (1 + bloch_x(u)*bloch_x(v) + u[:, 0].cos()*v[:, 0].cos())/2
    # Transfer order 00,01,10,11 for both source and destination pairs.
    c, s = torch.cos((v-u)/2), torch.sin((v-u)/2)
    h = torch.stack((c, -s, s, c), dim=-1)
    au = torch.stack((torch.cos(u/2), torch.sin(u/2)), dim=-1)
    av = torch.stack((torch.cos(v/2), torch.sin(v/2)), dim=-1)
    bit = torch.arange(4)
    xor = bit[:, None] ^ bit[None, :]
    trans = au[:, :, xor >> 1] * av[:, :, xor & 1] * h[:, :, None, :]
    row = x.new_zeros(len(x), 1, 4)
    row[:, 0, 0] = 1
    for site in range(n):
        row = row @ trans[:, site]
    return row.sum((1, 2)).square()


def vjp(fn, x, y, weights):
    k = fn(x, y)
    gx, gy = torch.autograd.grad(k @ weights, (x, y))
    return k.detach(), gx.detach(), gy.detach()


def correctness():
    rows = []
    for seed in (1701, 1702, 1703):
        rng = torch.Generator().manual_seed(seed)
        for n in (1, 2, 4, 6):
            x, y = (torch.randn(5, 3*n, generator=rng).requires_grad_() for _ in range(2))
            dx, dy = (torch.randn(z.shape, generator=rng)/math.sqrt(z.numel()) for z in (x, y))
            weights = torch.randn(5, generator=rng)
            for kind in ("f1", "f2", "p1"):
                fast = lambda a, b: specialized(a, b, n, kind)
                literal = lambda a, b: dense(a, b, n, kind)
                ref, alt = (vjp(fn, x, y, weights) for fn in (literal, fast))
                errs = [float((a-b).abs().max()) for a, b in zip(ref, alt)]
                with torch.no_grad():
                    half = 1e-5
                    plus = literal(x+half*dx, y+half*dy) @ weights
                    minus = literal(x-half*dx, y-half*dy) @ weights
                    fd = float(abs((plus-minus)/(2*half)-(alt[1]*dx).sum()-(alt[2]*dy).sum()))
                assert max(errs) <= 1e-10 and fd <= 2e-7
                rows.append(dict(seed=seed, n=n, kind=kind, value_error=errs[0], x_vjp_error=errs[1],
                                 y_vjp_error=errs[2], directional_error=fd))
    return rows


def boundaries():
    n = 4
    rng = torch.Generator().manual_seed(2346)
    x, y = (torch.randn(1, 2*n, generator=rng) for _ in range(2))
    shuffled = x.clone()
    shuffled[:, 0] += .67
    shuffled[:, n] -= .67
    changed = x.clone()
    changed[:, 0] += .67
    d = {}
    for kind in ("f1", "f2", "p1"):
        ref = dense(x, y, n, kind)
        d["same_sums_"+kind] = abs(float(ref-dense(shuffled, y, n, kind)))
        d["different_sum_"+kind] = abs(float(ref-dense(changed, y, n, kind)))
        assert d["same_sums_"+kind] < 1e-10 and d["different_sum_"+kind] > 1e-4
    for kind in ("f1", "f2"):
        d["outer_removed_"+kind] = abs(float(dense(x, y, n, kind)-dense(x, y, n, kind, final=False)))
        assert d["outer_removed_"+kind] < 1e-10
    d["also_remove_interior_f2"] = abs(float(dense(x,y,n,"f2")-specialized(2*x,2*y,n,"f1")))
    d["reverse_gate_schedule_f2"] = abs(float(dense(x,y,n,"f2")-dense(x,y,n,"f2",reverse=True)))
    right_different = gate_features(y, n, 1, final=False)
    left = gate_features(x, n, 1)
    d["endpoints_different_outer_f1"] = abs(float((left*right_different).sum().square()-dense(x,y,n,"f1")))
    z = torch.tensor([[math.pi/2, 0.]])
    d["projection_Bell_purity"] = float(dense(z, z, 2, "p1"))
    d["projection_before_entangler_purity"] = float(dense(z, z, 2, "p1", final=False))
    # Ry(a) then Rz(b) applied to |0>, two inputs of the same angle sum.
    def two_axis(a, b):
        return torch.tensor([complex(math.cos(a/2))*complex(math.cos(-b/2), math.sin(-b/2)),
                             complex(math.sin(a/2))*complex(math.cos(b/2), math.sin(b/2))])
    d["two_axis_same_sum_fidelity"] = float(torch.vdot(two_axis(math.pi/2,0),two_axis(0,math.pi/2)).abs()**2)
    for key in ("also_remove_interior_f2","reverse_gate_schedule_f2","endpoints_different_outer_f1"):
        assert d[key] > 1e-4
    for key, expected in (("projection_Bell_purity",.5), ("projection_before_entangler_purity",1.),
                          ("two_axis_same_sum_fidelity",.5)):
        assert abs(d[key]-expected) < 1e-12
    ranks = []
    n = 6
    z = torch.randn(1, 3*n, generator=rng)
    for r in (1, 2, 3):
        for final in (True, False):
            amps = gate_features(z, n, r, final=final)
            rank = [int(torch.linalg.matrix_rank(amps.reshape(2**k, -1), atol=1e-11, rtol=0))
                    for k in range(1,n)]
            bound = [2**min(k,n-k,r-int(not final)) for k in range(1,n)]
            assert all(a <= b for a, b in zip(rank,bound))
            ranks.append(dict(rounds=r, final=final, rank=rank, bound=bound))
    d["schmidt_ranks"] = ranks
    # Computational amplitudes for |Bell>^{tensor 3}, controls left, targets right.
    bell = torch.eye(8)/math.sqrt(8)
    d["changed_matching_rank"] = int(torch.linalg.matrix_rank(bell))
    assert d["changed_matching_rank"] == 8
    return d


def readouts():
    rows = []
    for r in (1, 2):
        u = torch.tensor([-math.pi/(3*r), 0., math.pi/(3*r)])
        def features(v):
            return gate_features(v[:, None], 1, r)
        def gram(v):
            return (v @ v.T).square()
        def p(v):
            return (v.sum(1)/math.sqrt(2)).square()
        a, b = features(u), features(-u)
        g = gram(a)
        err = float((g-gram(b)).abs().max())
        mse = float((p(a)-p(b)).square().mean())
        one = u.clone()
        one[0] *= -1
        incomplete = (g-gram(features(one))).abs()
        anchor = float(incomplete[1].max())
        missed = float(incomplete[0,2])
        assert err < 1e-12 and abs(mse-.5) < 1e-12 and anchor < 1e-12 and missed > .5
        rows.append(dict(rounds=r, teacher_gram=g.tolist(), gram_error=err, output_mse=mse,
                         teacher_probability=p(a).tolist(),student_probability=p(b).tolist(),
                         anchored_relation_error=anchor, unmeasured_relation_error=missed))
    return rows


def timings():
    rng = torch.Generator().manual_seed(94761)
    rows = []
    for n in (2,4,8,16,32,64):
        x, y = (torch.randn(8, 2*n,generator=rng).requires_grad_() for _ in range(2))
        w = torch.randn(8,generator=rng)
        for kind in (("f1","f2","p1") if n <= 8 else ("f2",)):
            for backend in ((dense,specialized) if n <= 8 else (specialized,)):
                def fn(a,b):
                    return backend(a,b,n,kind)
                for grad in (False,True):
                    def call():
                        if grad:
                            return vjp(fn,x,y,w)
                        with torch.no_grad():
                            return fn(x,y)
                    call()
                    samples = []
                    for _ in range(5):
                        start = time.perf_counter_ns()
                        call()
                        samples.append((time.perf_counter_ns()-start)/1e6)
                    rows.append(dict(n=n,D=2*n,P=8,kind=kind,backend=backend.__name__,
                                     mode="both_vjp" if grad else "forward",
                                     milliseconds=samples,median_ms=statistics.median(samples)))
    return rows


def git(*args):
    return subprocess.check_output(["git",*args],text=True,encoding="utf-8").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    ps = psutil.Process()
    allowed = ps.cpu_affinity()
    ps.cpu_affinity([max(allowed)])
    start = time.perf_counter()
    result = dict(protocol="REV-001-V1", UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  commit=git("rev-parse","HEAD"), dirty=git("status","--porcelain"),
                  python=sys.version,executable=sys.executable,torch=torch.__version__,
                  machine=platform.platform(),processor=platform.processor(),
                  cpu_affinity=ps.cpu_affinity(),torch_threads=torch.get_num_threads(),
                  interop_threads=torch.get_num_interop_threads(),dtype=str(torch.get_default_dtype()),
                  environment={k:os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
                  evidence_type="analytic derivation and CPU numerical check", dataset="generated float64 pairs",
                  gpu_seconds=0,qpu_shots=0,dependencies=[])
    for p in (Path(__file__),Path("research/protocols/REV-001-V1.md"),
              Path("workstreams/quantum_extensions/rev001/derivation.md"),
              Path("research/specifications/source_audit/SRC-001-S1.md")):
        result["dependencies"].append(dict(path=os.path.relpath(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    result.update(correctness=correctness(), boundaries=boundaries(), readout=readouts(), timings=timings())
    result["wall_seconds"] = time.perf_counter()-start
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(args.out, len(result["correctness"]), len(result["timings"]), result["wall_seconds"])


if __name__ == "__main__":
    main()
