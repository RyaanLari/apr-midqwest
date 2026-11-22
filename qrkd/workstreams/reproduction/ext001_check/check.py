"""Matrix- and arithmetic-only EXT-001 corroboration; no producer code or data."""
import cmath
import hashlib
import json
import math
import subprocess

REF = "8fb105c3c2578a986c06ee40f6f318b623574879"
REG = "research/specifications/extensions/EXT-001-R1.json"
CONFIG = "configs/experiments/ext_registry_v1.json"


def read_at(path):
    return subprocess.check_output(["git","show",f"{REF}:{path}"])


def matvec(m,v):
    return [sum(a*b for a,b in zip(row,v)) for row in m]


def ry(a):
    c,s=math.cos(a/2),math.sin(a/2)
    return [[c,-s],[s,c]]


def rz(b):
    return [[cmath.exp(-.5j*b),0],[0,cmath.exp(.5j*b)]]


def state(A,B,axes="YZ"):
    v=[1,0]
    for a,b in zip(A,B,strict=True):
        v=matvec(ry(a),v)
        v=matvec((rz if axes=="YZ" else ry)(b),v)
    return v


def bloch(v):
    u,v=v
    uv=u.conjugate()*v
    return (2*uv.real,2*uv.imag,abs(u)**2-abs(v)**2)


def kernels(v,w):
    # Open path with three idle Z=+1 spectators; their Bloch dots and the
    # first two neighboring parity products contribute 3 and 2 respectively.
    b,c=bloch(v),bloch(w)
    f=abs(sum(a.conjugate()*t for a,t in zip(v,w)))**2
    hs=(1+(3+sum(a*t for a,t in zip(b,c)))/4)/2
    zz=(1+(2+b[2]*c[2])/3)/2
    return [f,hs,(hs+zz)/2]


def close(x,y,tol=1e-12):
    assert abs(x-y)<=tol,(x,y)


def run():
    import itertools
    reg=json.loads(read_at(REG))
    cfg=json.loads(read_at(CONFIG))
    specs={m["id"]:m for m in reg["methods"]}
    factor={"axis":"axes","depth":"reps","edges":"edges","observable":"readout",
            "placement":"layout","placement_null":"layout"}
    contrasts={}
    for key,child in specs.items():
        if child["changed_factor"]=="anchor":
            continue
        parent=specs[child["parent"]]
        fields=["axes","reps","edges","readout","layout"]
        changed=[f for f in fields if child[f]!=parent[f]]
        assert changed==[factor[child["changed_factor"]]]
        assert set(child["views"])<=set(parent["views"])
        contrasts[key]=changed[0]
    assert set(cfg["cells4"])==set(specs) and len(cfg["cells8"])==2
    assert cfg["limits"]["max_promotion_slots"]==2
    q=math.pi/4
    vals={}
    for mode in ["YY","YZ"]:
        left=state([q,q],[0,0],mode)
        right=state([0,0],[q,q],mode)
        vals[mode]={"xy":kernels(left,right),"xx":kernels(left,left),"yy":kernels(right,right)}
    for x,y in zip(vals["YZ"]["xy"],[.5,7/8,41/48]):
        close(x,y)
    close(vals["YY"]["xy"][0],1)
    close(vals["YZ"]["xx"][2],11/12)
    close(vals["YZ"]["yy"][2],1)
    a,b=.37,-.49
    mixed=state([a,a],[b,b])
    expected=[math.cos(a/2)**2*cmath.exp(-1j*b)-math.sin(a/2)**2,
              math.sin(a)*math.cos(b/2)*cmath.exp(.5j*b)]
    for x,y in zip(mixed,expected):
        close(x,y)
    # Four-qubit ±GHZ branches have opposite phase on |1111>. Trace all but
    # one qubit via direct basis summation; neighbors' Z-products are +1.
    ghz=lambda sign: {(0,0,0,0):2**-.5,(1,1,1,1):sign*2**-.5}
    u,v=ghz(1),ghz(-1)
    def reduced(s,q):
        result=[[0.,0.],[0.,0.]]
        for x,amp in s.items():
            for y,bmp in s.items():
                if all(x[j]==y[j] for j in range(4) if j!=q):
                    result[x[q]][y[q]]+=amp*bmp
        return result
    hs_ghz=sum(sum(reduced(u,q)[i][j]*reduced(v,q)[j][i] for i,j in itertools.product(range(2),repeat=2))
               for q in range(4))/4
    parity=lambda s,i:sum((-1)**(bits[i]+bits[i+1])*amp**2 for bits,amp in s.items())
    parity_kernel=(1+sum(parity(u,i)*parity(v,i) for i in range(3))/3)/2
    ghz_eval=[sum(u[k]*v[k] for k in u)**2,hs_ghz,(hs_ghz+parity_kernel)/2]
    for x,y in zip(ghz_eval,[0,.5,.75]):
        close(x,y)

    a=math.pi/6
    def response(angles):
        return kernels(state(angles,[0,0]),[1,0])
    exact=[-math.sin(2*a),-math.sin(2*a)/4,-7*math.sin(2*a)/24]
    individual=[0.,0.,0.]
    for index in [0,1]:
        plus,minus=[a,a],[a,a]
        plus[index]+=math.pi/2
        minus[index]-=math.pi/2
        for k,(pos,neg) in enumerate(zip(response(plus),response(minus))):
            individual[k]+=(pos-neg)/2
    simultaneous=[(x-y)/2 for x,y in zip(response([a+math.pi/2]*2),response([a-math.pi/2]*2))]
    for x,y in zip(individual,exact):
        close(x,y)
    for wrong in simultaneous:
        close(wrong,0)
    raw=.31
    angle=lambda u:math.pi/2*math.tanh(u/math.sqrt(1+u*u/8))
    v=raw/math.sqrt(1+raw**2/8)
    analytic=-math.sin(2*angle(raw))*(math.pi/2)*(1-math.tanh(v)**2)*(1+raw**2/8)**(-1.5)
    eps=1e-5
    fd=(response([angle(raw+eps)]*2)[0]-response([angle(raw-eps)]*2)[0])/(2*eps)
    close(analytic,fd,1e-8)
    B=cfg["development"]["batch_size"]
    P=B*(B-1)//2
    G=2*4*2
    counts={"fidelity":{"student":P*(1+4*G),"teacher":P},
            "projected":{"student":3*B*(2+2*G),"teacher":3*B}}
    assert counts=={"fidelity":{"student":17940,"teacher":276},"projected":{"student":2448,"teacher":72}}
    for family,count in counts.items():
        count["cold_shots"]={s:s*(count["student"]+count["teacher"]) for s in cfg["development"]["shot_counts"]}
        count["ten_step_shots_per_step_at_64"]=64*(count["student"]+count["teacher"]/10)
    # Synthetic rule-3 guard. Separate two-of-three victories are insufficient.
    threshold=.01
    same_two=lambda cols:sum(all(v>=threshold for v in batch) for batch in zip(*cols))>=2
    assert not same_two([[.02,.02,0],[0,.02,.02],[.02,0,.02]])
    assert same_two([[.02,.02,0],[.02,.02,-.1],[.03,.04,0]])
    return {"registry_git_sha256":hashlib.sha256(read_at(REG)).hexdigest(),
            "contrasts":contrasts,"last_wire":vals,"mixed_axis_amplitude_error":max(abs(x-y) for x,y in zip(mixed,expected)),
            "ghz_phase_pair":ghz_eval,"analytic":exact,"occurrence_shifts":individual,"simultaneous_shifts":simultaneous,
            "raw_coordinate":{"analytic":analytic,"central_difference":fd,"abs_error":abs(analytic-fd)},
            "settings":counts,"same_batch_intersection_guard_passed":True}

if __name__ == "__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
