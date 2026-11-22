"""Closed-form reduced Bloch state, both-end Jacobian, independent noise statistics and charge probe."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

def bloch(a):
    v=np.zeros((len(a),3)); jac=np.zeros((len(a),4,3))
    v[:,0]=np.sin(a[:,0])*np.sin(a[:,1])
    v[:,2]=np.cos(a[:,0])
    jac[:,0,0]=np.cos(a[:,0])*np.sin(a[:,1])
    jac[:,1,0]=np.sin(a[:,0])*np.cos(a[:,1])
    jac[:,0,2]=-np.sin(a[:,0])
    return v,jac


def ideal(s,t,pairs):
    v,j=bloch(s)
    w,_=bloch(t)
    grad=np.zeros_like(s)
    residual=[]
    for a,b in pairs:
        r=(v[a]@v[b]-w[a]@w[b])/2
        residual.append(r)
        grad[a]+=r*(j[a]@v[b])/(2*len(pairs))
        grad[b]+=r*(j[b]@v[a])/(2*len(pairs))
    return .5*np.mean(np.square(residual)),grad


def verify(out):
    sys.path.insert(0,str(out/"source"/"src"))
    from qrkd import physical_sampling as impl, sampled_training as sampled
    s=np.array([[.8,-.3,.1,.2],[1.3,.6,-.7,1.1],[-.5,1.1,.27,-.8]])
    t=np.array([[.4,.9,-.1,.14],[.1,-.7,.55,-1.2],[.6,.7,.4,.2]])
    pairs=np.array([[0,1],[1,0],[0,0],[2,0],[0,1],[1,2]])
    val,grad=ideal(s,t,pairs)
    fd=np.empty_like(s)
    for loc in np.ndindex(s.shape):
        eps=np.zeros_like(s);eps[loc]=1e-6
        fd[loc]=(ideal(s+eps,t,pairs)[0]-ideal(s-eps,t,pairs)[0])/(2e-6)
    tape=impl.make_tape(s,t,pairs,"first_wire_hs",1)
    native=impl.exact(tape)
    errors={"loss":abs(val-float(native["loss"][0])),"gradient":float(np.max(abs(grad-native["gradient"][0]))),
            "central_fd":float(np.max(abs(fd-grad))),"pauli":float(np.max(abs(tape.student-bloch(s)[0])))}
    if max(errors.values())>1e-9:
        raise ValueError(errors)
    data=[]
    for law in ("physical","gaussian"):
        for q in (64,1024):
            n=1024
            observations=[]
            for i in range(n):
                estimate,_,student,teacher=sampled.measure(tape,q=q,gaussian=law=="gaussian",
                    student_seed=97000+i,teacher_seed=37000+i,key=("analytic",),source_angles=s)
                if (student,teacher)!=(99,18):
                    raise ValueError("Self-pair resource accounting mismatch")
                observations.append(np.r_[estimate.loss,estimate.gradient.ravel()])
            v=np.array(observations); truth=np.r_[val,grad.ravel()]
            sd=v.std(axis=0,ddof=1); diff=v.mean(axis=0)-truth
            z=np.divide(abs(diff),sd/np.sqrt(n),out=np.zeros_like(diff),where=sd>0)
            if max(z)>5:
                raise ArithmeticError((law,q,max(z)))
            e=np.array([-.61,.13,.71]); expected=(1-e**2)/q
            samples=impl.means(np.random.default_rng(73139),e,q,25000,gaussian=law=="gaussian",signed=True)
            var=samples.var(axis=0,ddof=1)
            discrepancy=float(max(abs(var/expected-1)))
            if discrepancy>.04:
                raise ArithmeticError("Conditional axis variance mismatch")
            data.append(dict(law=law,q=q,n=n,loss=float(v[:,0].mean()),loss_mc_se=float(sd[0]/np.sqrt(n)),
                         maximum_z=float(max(z)),gradient_trace_variance=float(np.sum(sd[1:]**2)),
                         gradient_l2_snr=float(np.linalg.norm(grad)/np.linalg.norm(sd[1:])),
                         raw_pauli_variance_max_relative_error=discrepancy,physical_qpu_shots=0))
    results={"closed_form":"v=(sin(a0)*sin(a1),0,cos(a0)); K=(1+v.u)/2","errors":errors,
             "ideal_loss":val,"ideal_gradient":grad.tolist(),"independent_draws":data,
             "three_rows_with_self":{"student_equivalent_settings":99,"teacher_equivalent_settings":18},
             "three_rows_no_self":{"student_equivalent_settings":90,"teacher_equivalent_settings":9}}
    (out/"witness.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    print(json.dumps(errors))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    verify(p.parse_args().out)
