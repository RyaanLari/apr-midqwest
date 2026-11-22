"""Independent checks of archived teacher predictors, native geometry and exact rank reference."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import zipfile

for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[3]
PIN="f268cf6a591fe1e5d9d39b5599958174b0f5d333"
H="a69940bce95e3c8dee7cd549c56710431d875689"
EN="746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d"
CD="workstreams/classical_baselines/language_predictive_geometry/"
OLD="handoff/language-minilm-v1/peer/fit-only-alternative/"
WD=OLD+"selected-native-rows/"
EDGES=((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))
VIEWS={"all_unique_edges":tuple(range(6)),"native_duplicate_occurrences":(0,3,0,5)}
M=("native_r1","row_l2_r1","hidden_cosine")
P=tuple(itertools.permutations(range(4)))
BATCH=(10,34,52,73,94,115)


def raw(ref,path):return subprocess.check_output(["git","show",ref+":"+path],cwd=ROOT)


def module(name):
    b=raw(PIN,CD+name+".py")
    m=ModuleType(name)
    sys.modules[name]=m
    exec(compile(b,CD+name+".py","exec"),m.__dict__)
    return m,sha256(b).hexdigest()


def rank(x):
    order=sorted(range(len(x)),key=x.__getitem__)
    result=[0]*len(x)
    i=0
    while i<len(order):
        g=[j for j in order[i:] if abs(x[j]-x[order[i]])<=1e-12]
        for j in g:result[j]=2*i+len(g)+1  # Twice the ordinary midrank.
        i+=len(g)
    return tuple(result)


def corr(x,y):
    # The average midrank is (m+1)/2 even for ties.
    a=[v-len(x)-1 for v in x];b=[v-len(y)-1 for v in y]
    d=math.sqrt(sum(q*q for q in a)*sum(q*q for q in b))
    return sum(q*t for q,t in zip(a,b))/d if d else None


def samples(refs,js,view):
    ref=rank([refs[k] for k in view])
    out=[]
    for perm in P:
        mapped=[EDGES.index(tuple(sorted((perm[EDGES[k][0]],perm[EDGES[k][1]])))) for k in view]
        out.append(corr(ref,rank([js[k] for k in mapped])))
    return out


def independent_counts(blocks,observed,two):
    # Dynamic programming on a fixed grid with a verified roundoff enclosure.
    # Window correlations round by <= 0.5e-15. Confirm that interval ambiguity cannot change a tail.
    scale=10**15
    dist={0:1}
    for support in blocks:
        freq=Counter(round(v*scale) for v in support)
        accum=Counter()
        for k,n in dist.items():
            for v,m in freq.items():accum[k+v]+=n*m
        dist=accum
    threshold=(abs(observed) if two else observed)-1e-12
    pad=(len(blocks)+3)*2e-15
    def count(t):return sum(n for k,n in dist.items() if (abs(k) if two else k)/scale>=t)
    hi,lo=count(threshold+pad),count(threshold-pad)
    assert hi==lo,"Rounding ambiguous, requires an alternate exact comparison"
    return hi,sum(dist.values())


def hidden(h):
    def norm(v):return math.sqrt(math.fsum(k*k for k in v))
    out={}
    for name in M:
        if name==M[2]:
            out[name]=[1-math.fsum(x*y for x,y in zip(h[i],h[j]))/(norm(h[i])*norm(h[j])) for i,j in EDGES]
            continue
        bb=[[math.fsum(row[t:t+24])/24 for t in range(0,768,24)] for row in h]
        ang=[[math.fsum(b[q::4])/(math.sqrt(32) if name==M[0] else max(norm(b),1e-12)) for q in range(4)] for b in bb]
        # Calculate physical-basis amplitudes by inverse staircase action on each output bit string.
        states=[]
        for vec in ang:
            amp=[]
            for index in range(16):
                bits=[(index>>(3-k))&1 for k in range(4)]
                original=[bits[0]]+[bits[k]^bits[k-1] for k in range(1,4)]
                amp.append(math.prod((math.sin if bit else math.cos)(a/2) for bit,a in zip(original,vec)))
            states.append(amp)
        out[name]=[1-math.fsum(a*b for a,b in zip(states[i],states[j]))**2 for i,j in EDGES]
    return out


def features():
    packed=raw(H,WD+"selected-native-rows.npz")
    assert sha256(packed).hexdigest()=="2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460"
    manifest=json.loads(raw(H,WD+"manifest.json"))
    reg=json.loads(raw(EN,OLD+"enrollment.json"))
    previously=json.loads((Path(__file__).resolve().parent.parent/"language_r1_approx_remote_review"/"selected_rows.json").read_bytes())
    docs=set();xs={};ids={}
    with zipfile.ZipFile(BytesIO(packed)) as z:
        for b in BATCH:
            m=next(m for m in manifest["members"] if (m["batch_index"],m["role"])==(b,"teacher"))
            r=next(r for r in reg["batches"] if r["actual_zero_based"]==b)
            a=np.load(BytesIO(z.read(m["member"])),allow_pickle=False)
            assert a.dtype==np.dtype("<f4") and a.shape==(4,768) and sha256(a.tobytes()).hexdigest()==m["selected_raw_sha256"]
            w=r["full_B4"][0]
            doc=w["document_id"]
            assert doc.startswith("wikitext2:train:") and doc not in docs and w["start"]+64==w["first_owned"]
            docs.add(doc)
            for i,(pos,key,mapping) in enumerate(zip(r["positions_row0"],r["keys"],m["row_map"],strict=True)):
                assert (pos,mapping["source_physical_window_index"],mapping["source_token_position"])==((63,84,105,126)[i],0,pos)
                assert key==mapping["source_key"] and key["offset"]==w["start"]+pos and w["first_owned"]<=key["offset"]+1<w["end"]
                assert sha256(a[i].tobytes()).hexdigest()==mapping["row_raw_sha256"]
            xs[b]=a
            ids[b]={"article":doc,"positions":r["positions_row0"],"data":m["selected_raw_sha256"]}
    assert len(docs)==6 and previously
    return xs,ids


def preflight():
    g,geometry_hash=module("geometry")
    p,probe_hash=module("probe")
    x,ids=features()
    observed,receipt=p.load_selected(ROOT)
    assert list(x)==list(BATCH) and all(np.array_equal(h,x[b]) for b,h,_ in observed)
    worst=0
    for b,h,_ in observed:
        ref=hidden(h.astype(float).tolist())
        got,_=g.hidden_distances(h,verify=True)
        worst=max(worst,max(abs(v-w) for k in M for v,w in zip(ref[k],got[k])))
    assert worst<1e-12
    # Two binary distributions (.8,.2) and (.2,.8), plus shifts and an extreme concentrated row.
    l=2*math.log(4)
    logits=np.array([[l,0],[0,l],[l+300,300],[3000,-3000]])
    prob=.8
    analytic=math.log(2)+prob*math.log(prob)+(1-prob)*math.log(1-prob)
    js=g.edge_distances_from_logits(logits)
    assert abs(js[0]-analytic)<1e-14 and abs(js[1])<1e-14 and np.all(np.isfinite(js))
    # Single wire coordinate with known periodic return and native zero-overlap antipode.
    h=np.ones((4,768))
    h[1,:24]+=math.pi*math.sqrt(32)
    h[2,:24]+=2*math.pi*math.sqrt(32)
    h[3,:24]-=.37
    ang,_=g.hidden_distances(h,verify=True)
    assert abs(ang[M[0]][0]-1)<1e-13 and abs(ang[M[0]][1])<1e-13
    e0=np.arange(6,dtype=float)
    e1=np.array([0,1,3,2,5,4.])
    arms={m:v for m,v in zip(M,(e0,e1,e0[::-1]))}
    runtime=g.measure([(0,arms,e0),(1,arms,e1)])
    for label,view in VIEWS.items():
        a=samples(e0,e0,view);b=samples(e0,e1,view)
        thr=a[0]+b[0]
        brute=sum(i+j>=thr-1e-12 for i,j in itertools.product(a,b))
        tail=runtime[label]["summary"][M[0]]
        assert (brute,24**2)==independent_counts([a,b],thr,False)==(tail["tail_count"],tail["total_endpoint_permutations"])
    assert rank([0.,.7e-12,1.4e-12,3.])==(3,3,6,8)
    return dict(geometry_sha256=geometry_hash,probe_sha256=probe_hash,cache=ids,fit_tape=receipt["fit_tape_sha256"],
                max_all_six_hidden_discrepancy=worst,binary_js_expected_nats=analytic,binary_js_result=js[0],
                one_wire_pi_distance=ang[M[0]][0],one_wire_2pi_distance=ang[M[0]][1],
                brute_all_edge_two_window=runtime["all_unique_edges"]["summary"][M[0]]["tail_count"],
                brute_duplicate_two_window=runtime["native_duplicate_occurrences"]["summary"][M[0]]["tail_count"],
                joint_synthetic_null_size=24**2)


if __name__=="__main__":
    psutil.Process().cpu_affinity([1])
    print(json.dumps(preflight(),indent=2,sort_keys=True,allow_nan=False))
