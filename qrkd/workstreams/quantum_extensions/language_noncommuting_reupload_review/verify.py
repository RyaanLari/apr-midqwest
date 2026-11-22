"""One-thread, model-free replay from archived raw features and six teacher JS references."""
from io import BytesIO
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json
import math
import subprocess
import psutil
from circuit import EPS, NATIVE, dense, dense_angles, np, overlap, score_grad, separable, split, torch

ROOT=Path(__file__).resolve().parents[3]
FEATURE="a69940bce95e3c8dee7cd549c56710431d875689:handoff/language-minilm-v1/peer/fit-only-alternative/selected-native-rows/"
JS="7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4:handoff/language-minilm-v1/peer/w2-pred-geom-pre/result.json"
ALL=np.array(list(combinations(range(4),2)),dtype=np.int64)
SIGNED=np.array([.3,-.4,.8,-.6])
METHODS=("candidate","original","no_cnot")


def raw(spec):
    return subprocess.check_output(["git","show",spec],cwd=ROOT)


def digest(x):
    return sha256(x).hexdigest()


def rank(values):
    order=np.argsort(values,kind="stable")
    out=np.empty(len(order))
    begin=0
    while begin<len(out):
        end=begin+1
        while end<len(out) and abs(values[order[end]]-values[order[begin]])<=1e-12:
            end+=1
        out[order[begin:end]]=(begin+end+1)/2
        begin=end
    return out


def cosine(u,v):
    d=np.linalg.norm(u)*np.linalg.norm(v)
    if d==0:
        return None
    return float(np.ravel(u)@np.ravel(v)/d)


def rho(a,b):
    x,y=rank(a),rank(b)
    return cosine(x-x.mean(),y-y.mean())


def inputs():
    members=json.loads(raw(FEATURE+"manifest.json"))
    blob=raw(FEATURE+"selected-native-rows.npz")
    assert digest(blob)==members["archive_sha256"]=="2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460"
    refs=raw(JS)
    assert digest(refs)=="6a7b6358827a8df4fba1bf8b50ed29ee08ec3417989e5213c8201b10ce134406"
    archive=np.load(BytesIO(blob),allow_pickle=False)
    rows={r["batch_index"]:r for r in json.loads(refs)["distance_rows"]}
    assert list(rows)==[10,34,52,73,94,115]
    data={}
    for member in members["members"]:
        k,role=member["batch_index"],member["role"]
        a=archive[member["member"][:-4]]
        assert a.shape==(4,{"teacher":768,"student":384}[role]) and a.dtype.str=="<f4"
        assert digest(a.tobytes())==member["selected_raw_sha256"]
        identity=rows[k]["identity"]
        assert [r["source_key"] for r in member["row_map"]]==identity["keys"]
        assert [r["source_token_position"] for r in member["row_map"]]==identity["positions"]
        assert identity["physical_row"]==0 and all(r["source_physical_window_index"]==0 for r in member["row_map"])
        data[k,role]=a.astype(float)
    return rows,data


def loss(s,t,method):
    v,pull=score_grad(s,NATIVE,method)
    w,_=score_grad(t,NATIVE,method)
    residual=v-w
    return .025*np.mean(residual**2)/2,pull(.025*residual/4),pull(SIGNED)


def dense_compare(s,t,method,dtype):
    x=torch.tensor(s,dtype=dtype,requires_grad=True)
    y=torch.tensor(t,dtype=dtype,requires_grad=True)
    val=dense(x,NATIVE,method)
    target=dense(y.detach(),NATIVE,method)
    loss0=.025*torch.nn.functional.huber_loss(val,target,delta=1,reduction="mean")
    lx,ly=torch.autograd.grad(loss0,(x,y),retain_graph=True,allow_unused=True)
    sx,sy=torch.autograd.grad(val@torch.tensor(SIGNED,dtype=dtype),(x,y),allow_unused=True)
    assert ly is None and sy is None
    expected,g,signed=loss(s,t,method)
    rows=[(x.detach(),s),(y.detach(),t)]
    value_error=max(float(np.max(abs(dense(u,ALL,method).numpy()-score_grad(v,ALL,method)[0]))) for u,v in rows)
    return dict(value=value_error,weighted_huber=abs(float(loss0.detach())-expected),
                raw_weighted=float(np.max(abs(lx.numpy()-g))),raw_signed=float(np.max(abs(sx.numpy()-signed))))


def synthetic():
    generator=np.random.default_rng(29571)
    worst=0.
    for n in (1,2,4,7):
        a,b,c,d=generator.normal(0,2.5,size=(4,n))
        uv,_=overlap(a,b,c,d)
        vu,_=overlap(c,d,a,b)
        same,der=overlap(a,b,a,b)
        zero,_=overlap(a,b,c,b)
        factored,_=overlap(a,b,c,d,False)
        state=dense_angles(torch.tensor(np.stack((a,c))),torch.tensor(np.stack((b,d))))
        accurate=torch.vdot(state[0],state[1]).item()
        worst=max(worst,abs(uv-accurate),abs(uv-vu.conjugate()),abs(same-1),float(np.max(abs(der))),abs(zero-np.prod(np.cos((a-c)/2))),abs(factored-separable(a,b,c,d)))
    angles=np.array([np.pi/2,0])
    phases=np.array([0.,np.pi])
    bell,_=overlap(angles,phases*0,angles,phases)
    product=separable(angles,phases*0,angles,phases)
    # First angle creates a Bell pair; a relative Z on the target changes its fidelity from one to zero.
    assert worst<=1e-12 and abs(bell)**2<1e-20 and abs(abs(product)**2-1)<1e-12
    impulse=np.eye(32)
    a,b,_=split(impulse)
    assert np.array_equal(a+b,np.tile(np.eye(4),(8,1)))
    x=generator.normal(size=(4,384))
    # Strictly nonzero upstream phase/rotation response, exercising row-L2 at, below, above and zero.
    y=np.zeros((4,32))
    y[0,0],y[1,0],y[2,0]=EPS,.25*EPS,2*EPS
    v,p=score_grad(y,NATIVE,"candidate")
    y0=torch.tensor(y,dtype=torch.float64,requires_grad=True)
    q=dense(y0,NATIVE,"candidate")
    g,=torch.autograd.grad(q@torch.tensor(SIGNED),y0)
    nearerr=float(np.max(abs(g.numpy()-p(SIGNED))))
    scale=float(np.max(abs(g.numpy())))
    assert scale>0 and nearerr/scale<1e-12
    combos=np.array([[0,1],[1,0],[0,0],[2,1],[0,1]],np.int64)
    val,adj=score_grad(x,combos,"candidate")
    c=np.array([.5,-.8,1.7,-.6,2.])
    uv,j=score_grad(x,np.array([[0,1],[1,2]]),"candidate")
    dup=float(np.max(abs(adj(c)-j(np.array([1.7,-.6])))))
    assert dup<1e-14 and abs(val[2]-1)<1e-14
    return dict(max_amplitude_control_error=worst,bell_phase_fidelity=abs(bell)**2,product_phase_fidelity=abs(product)**2,
                duplicate_reversal_self_vjp_error=dup,near_epsilon_raw_signed_absolute_error=nearerr,
                near_epsilon_raw_signed_relative_error=nearerr/scale,impulses=32)


def main():
    cases={};stats=[]
    rows,features=inputs()
    structural=synthetic()
    for k,reference in rows.items():
        s,t=(features[k,r] for r in ("student","teacher"))
        js=np.array(reference["js_nats"])
        vals={};rhos={};grad={};err={};dists={};angles={}
        for method in METHODS:
            vals[method]={r:score_grad(h,ALL,method)[0] for r,h in (("student",s),("teacher",t))}
            dists[method]=1-vals[method]["teacher"]
            rhos[method]=rho(dists[method],js)
            val,grad[method],signed=loss(s,t,method)
            assert val>0 and np.linalg.norm(grad[method])>0
            err[method]={tag:dense_compare(s,t,method,dt) for tag,dt in (("fp64",torch.float64),("fp32",torch.float32))}
            direction=np.sin(np.arange(s.size).reshape(s.shape)*.173+1.8)
            direction/=np.linalg.norm(direction)
            finite=(loss(s+1e-4*direction,t,method)[0]-loss(s-1e-4*direction,t,method)[0])/2e-4
            err[method]["central_directional"]=abs(finite-float(np.sum(grad[method]*direction)))
            assert max(err[method]["fp64"][z] for z in ("weighted_huber","value","raw_weighted"))<1e-10
            assert err[method]["fp64"]["raw_signed"]<1e-9 and err[method]["central_directional"]<1e-9
        tcos=t/np.linalg.norm(t,axis=1,keepdims=True)
        dists["hidden_cosine"]=1-np.sum(tcos[ALL[:,0]]*tcos[ALL[:,1]],axis=1)
        for view,prior in (("original","row_l2_r1"),("hidden_cosine","hidden_cosine")):
            np.testing.assert_allclose(dists[view],reference["dissimilarities"][prior],rtol=0,atol=1e-12)
        rhos["hidden_cosine"]=rho(dists["hidden_cosine"],js)
        counts={};mx={}
        for role,h in (("student",s),("teacher",t)):
            a,b,_=split(h)
            angles[role]={"a":a.tolist(),"b":b.tolist()}
            delta=abs(vals["candidate"][role]-vals["no_cnot"][role])
            counts[role]=int(np.sum(delta>1e-10));mx[role]=float(delta.max())
            for i,j in ALL:
                assert abs(abs(separable(a[i],b[i],a[j],b[j]))**2-vals["no_cnot"][role][np.where((ALL==[i,j]).all(1))[0][0]])<1e-12
        shift=1-cosine(grad["candidate"],grad["original"])
        cases[k]=dict(js=js.tolist(),predictive_rho=rhos,teacher_dissimilarities={m:a.tolist() for m,a in dists.items()},
                      student_weighted_raw_gradient_l2={m:float(np.linalg.norm(g)) for m,g in grad.items()},
                      student_direction_change=shift,entangler_edge_count=counts,entangler_abs_max=mx,
                      predictive_ranks={m:rank(a).tolist() for m,a in dists.items()},checks=err,angle_arrays=angles)
        stats.append((rhos["candidate"],rhos["original"],rhos["no_cnot"],rhos["hidden_cosine"],shift))
    arr=np.array(stats);u,v,w,f,delta=arr.mean(0);wins=int(np.sum(arr[:,0]>arr[:,1]));med=float(np.median(arr[:,4]))
    rules=dict(mean_gain=bool(u-v>=.05),wins=bool(wins>=4),no_cnot=bool(u>=w),gradient_shift=bool(med>=.1),
               entangler_each_role=all(sum(c["entangler_edge_count"][r] for c in cases.values())>0 for r in ("teacher","student")))
    return dict(input_commit=FEATURE,js=JS,synthetic=structural,mean_candidate=u,mean_original=v,mean_separable=w,
                mean_hidden_cosine=f,mean_gain=u-v,strict_wins=wins,median_raw_gradient_change=med,gates=rules,
                eligible=all(rules.values()),cases=cases)


if __name__=="__main__":
    psutil.Process().cpu_affinity([2])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(main(),indent=2,allow_nan=False))
