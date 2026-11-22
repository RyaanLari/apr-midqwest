"""Tiny ideal-state specification oracle for EXT-001. No learning or data-bank reads."""
import argparse
import cmath
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from qrkd import numerics as dense

REGISTRY = Path("research/specifications/extensions/EXT-001-R1.json")
DESIGN = Path("configs/experiments/ext_registry_v1.json")


def normalize(u):
    if not all(math.isfinite(x) for x in u):
        raise ValueError("Features must be finite")
    scale = math.sqrt(1 + math.fsum(x*x for x in u) / len(u))
    return [math.pi/2 * math.tanh(x/scale) for x in u]


def flat_angles(row, n):
    if len(row) < 2*n:
        raise ValueError("A flat row needs at least two coordinates per wire")
    boundaries = [k*len(row)//(2*n) for k in range(2*n+1)]
    groups = [row[i:j] for i,j in zip(boundaries, boundaries[1:])]
    return normalize([math.fsum(g)/len(g) for g in groups])


def spatial_angles(image, n):
    if not image or not image[0] or not image[0][0]:
        raise ValueError("Missing CNN activation grid")
    h, w, cols = len(image[0]), len(image[0][0]), n//2
    if h < 2 or w < cols or any(len(c)!=h or any(len(r)!=w for r in c) for c in image):
        raise ValueError("Invalid or undersized CNN activation grid")
    means, rms = [], []
    for r in range(2):
        for q in range(cols):
            values = [c[i][j] for c in image for i in range(r*h//2, (r+1)*h//2)
                      for j in range(q*w//cols, (q+1)*w//cols)]
            means.append(math.fsum(values)/len(values))
            rms.append(math.sqrt(math.fsum(v*v for v in values)/len(values)+1e-8))
    return normalize(means+rms)


def wire_order(layout, n):
    if layout == "row_major":
        return list(range(n))
    if n == 4 and layout == "snake":
        return [0,1,3,2]
    if n == 4 and layout == "permuted":
        return [0,3,1,2]
    raise ValueError("Unknown or unsupported placement")


def state(angles, method, shift=None):
    n = len(angles)//2
    result = dense.zero_state(n)
    for repetition in range(method["reps"]):
        for wire, site in enumerate(wire_order(method["layout"], n)):
            for channel, axis in enumerate(method["axes"]):
                k = channel*n + site
                angle = angles[k] + (shift[2] if shift and shift[:2]==(repetition,k) else 0)
                if axis == "Y":
                    result = dense.apply_ry(result, wire, angle)
                elif axis == "Z":
                    phase = cmath.exp(0.5j*angle)
                    result = tuple(v*(phase if (i >> wire) & 1 else phase.conjugate())
                                   for i,v in enumerate(result))
                else:
                    raise ValueError(axis)
        for target in range(1,n):
            control = target-1 if method["edges"]=="open" else 0
            result = dense.apply_cnot(result,control,target)
    return result


def zz(s, wire):
    return math.fsum(abs(a)**2 * (1 - 2*(((i>>wire)^(i>>(wire+1))) & 1))
                     for i,a in enumerate(s))


def kernel(s, t, kind):
    n = dense.state_width(s)
    if kind == "fidelity":
        return dense.fidelity(s,t)
    local = math.fsum(dense.density_overlap(dense.reduced_density(s,q),
                                            dense.reduced_density(t,q)) for q in range(n))/n
    if kind == "hs1":
        return local
    if kind == "hs1zz":
        parity = (1 + math.fsum(zz(s,q)*zz(t,q) for q in range(n-1))/(n-1))/2
        return (local+parity)/2
    raise ValueError(kind)


def registry_checks(reg, design):
    ms = {m["id"]:m for m in reg["methods"]}
    assert len(ms)==len(reg["methods"])==design["limits"]["max_registered_methods"]
    assert list(ms)==design["cells4"] and reg["width8_only"]==design["cells8"]
    fields={"axis":"axes","depth":"reps","edges":"edges","observable":"readout",
            "placement":"layout","placement_null":"layout"}
    for m in ms.values():
        if m["changed_factor"]=="anchor":
            assert m["parent"]=="S02-index-bc5f6bd8"
            continue
        p=ms[m["parent"]]
        changed={k for k in ("axes","reps","edges","readout","layout") if m[k]!=p[k]}
        assert changed=={fields[m["changed_factor"]]}, (m["id"],changed)
    return ms


def fixture(n, offset):
    return [[[((7*c+5*r+3*k+offset*(1+r+c*k))%17-8)/6 for k in range(n)]
             for r in range(4)] for c in range(2)]


def check():
    import numpy as np
    reg=json.loads(REGISTRY.read_text(encoding="utf-8-sig"))
    design=json.loads(DESIGN.read_text(encoding="utf-8-sig"))
    methods=registry_checks(reg,design)
    assert flat_angles([1,3,5,7,9,11,13,15],4)==normalize([1,3,5,7,9,11,13,15])
    assert flat_angles(list(range(9)),4)==normalize([0,1,2,3,4,5,6,7.5])
    analytic_grid=[[[1,2],[3,4]], [[-1,-2],[-3,-4]]]
    expected=normalize([0.0]*4+[math.sqrt(v*v+1e-8) for v in (1,2,3,4)])
    assert max(abs(a-b) for a,b in zip(spatial_angles(analytic_grid,4),expected))<1e-14
    bell=(2**-0.5,0,0,2**-0.5)
    assert abs(kernel(bell,bell,"hs1")-.5)<1e-13
    assert abs(kernel(bell,bell,"hs1zz")-.75)<1e-13
    records=[]
    for n in reg["widths"]:
        ids=design["cells4"] if n==4 else design["cells8"]
        a,b,c=[spatial_angles(fixture(n,offset),n) for offset in (0,4,7)]
        for mi in ids:
            m=methods[mi]
            sa,sb,sc=[state(row,m) for row in (a,b,c)]
            ss=[sa,sb,sc]
            g=np.array([[kernel(x,y,m["readout"]) for y in ss] for x in ss])
            assert np.max(np.abs(g-g.T))<1e-13 and g.min()>=-1e-13 and g.max()<=1+1e-13
            assert np.linalg.eigvalsh(g).min()>-1e-12
            assert all(abs(dense.norm_squared(x)-1)<1e-12 for x in ss)
            if m["readout"]=="fidelity":
                assert np.max(abs(np.diag(g)-1))<1e-12
            if m["axes"]=="YY":
                reference=dense.encode_state(a,n,m["reps"])
                assert max(abs(u-v) for u,v in zip(sa,reference))<1e-12
            pos=n+1
            def shifted_k(row,shift=None):
                return kernel(state(row,m,shift),sb,m["readout"])
            shifted=math.fsum((shifted_k(a,(r,pos, math.pi/2))-shifted_k(a,(r,pos,-math.pi/2)))/2
                              for r in range(m["reps"]))
            step=1e-5
            left,right=a.copy(),a.copy()
            left[pos]+=step
            right[pos]-=step
            fd=(shifted_k(left)-shifted_k(right))/(2*step)
            assert abs(fd-shifted)<2e-8
            records.append({"method":mi,"n":n,"gram":g.tolist(),"angle_coordinate":pos,
                            "occurrence_shift":shifted,"central_difference":fd})
    parent_change={}
    base={r["method"]:np.array(r["gram"]) for r in records if r["n"]==4}
    for mi,m in methods.items():
        if m["parent"] in base:
            diff=float(np.max(abs(base[mi]-base[m["parent"]])))
            assert diff>1e-9,(mi,diff)
            parent_change[mi]=diff
    return {"cells":records,"changed_edge_max_gram_difference":parent_change,
            "analytic_controls":["flat bins","spatial bins","Bell HS1=.5","Bell mixed=.75",
                                 "YY matches existing encoding","parameter shift per gate occurrence"],
            "precision":"binary64 / complex128","numpy":np.__version__,
            "class":"specification fingerprints on fixed synthetic data"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_output",type=Path)
    out=parser.parse_args().new_output
    out.mkdir(parents=True,exist_ok=False)
    begin=dt.datetime.now(dt.timezone.utc)
    cpu=time.process_time()
    answer=check()
    end=dt.datetime.now(dt.timezone.utc)
    answer.update(start_utc=begin.isoformat(),finish_utc=end.isoformat(),
                  wall_seconds=(end-begin).total_seconds(),process_cpu_seconds=time.process_time()-cpu,
                  pid=os.getpid(),platform=platform.platform(),python=sys.version,
                  commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  dirty=subprocess.check_output(["git","status","--porcelain"],text=True).strip(),
                  inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (REGISTRY,DESIGN,Path("src/qrkd/numerics.py"),Path(__file__))},
                  task="EXT-001",protocol="EXT-001-D1",run_id=out.name,seeds=None)
    (out/"fingerprints.json").write_text(json.dumps(answer,indent=2)+"\n",encoding="utf-8")
    print("Validated",len(answer["cells"]),"registry cells")


if __name__=="__main__":
    main()
