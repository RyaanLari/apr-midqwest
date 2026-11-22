"""Independent four-wire Ry/CNOT statevector and explicit marginal traces."""

from itertools import combinations
import math

import torch

WIRES=4
DIM=1<<WIRES
EPS=1e-12
WEIGHT=.025
ALL_EDGES=tuple(combinations(range(4),2))
NATIVE_EDGES=((0,1),(1,2),(0,1),(2,3))
SIGNED=(.3,-.4,.8,-.6)


def raw_angles(raw):
    if raw.ndim!=2 or raw.shape[1]%32 or raw.shape[1]==0 or not raw.is_floating_point():
        raise ValueError("Expected rows of 32 nonempty contiguous groups.")
    m=raw.reshape(raw.shape[0],32,-1).mean(-1)
    norm=torch.linalg.vector_norm(m,dim=1,keepdim=True)
    unit=m/norm.clamp_min(EPS)
    # Independent cumulative sums from the wire-label rule, no role-dependent width scale.
    return torch.stack([sum(unit[:,j] for j in range(q,32,WIRES)) for q in range(WIRES)],dim=1)


def ry(theta):
    c=torch.cos(theta/2)
    s=torch.sin(theta/2)
    return torch.stack((torch.stack((c,-s)),torch.stack((s,c))))


def cnot(control,target):
    destination=[x^((1<<target) if x&(1<<control) else 0) for x in range(DIM)]
    matrix=torch.zeros(DIM,DIM,dtype=torch.float64)
    for source,end in enumerate(destination):
        matrix[end,source]=1
    return matrix


CNOTS=tuple(cnot(q,q+1) for q in range(3))


def dense_states(angles,with_cnots=True):
    """Use LSB wire zero in a full dense 16×16 unitary acting on |0000>."""
    if angles.ndim!=2 or angles.shape[1]!=WIRES:
        raise ValueError("Expected four finite angles per state.")
    base=angles.new_zeros(DIM)
    base[0]=1
    prepared=[]
    for row in angles:
        matrix=ry(row[3])
        for q in (2,1,0):
            matrix=torch.kron(matrix,ry(row[q]))
        vector=matrix@base
        if with_cnots:
            for gate in CNOTS:
                vector=gate.to(vector)@vector
        prepared.append(vector)
    return torch.stack(prepared)


def marginals(states):
    """Explicitly sum |i,e><j,e| over each eight-component environment."""
    results=[]
    for wire in range(WIRES):
        other=[i for i in range(DIM) if not i&(1<<wire)]
        off=states[:,other]
        on=states[:,[i|(1<<wire) for i in other]]
        columns=(off,on)
        results.append(torch.stack([torch.stack([
            (left*right.conj()).sum(-1) for right in columns],dim=-1) for left in columns],dim=-2))
    return torch.stack(results,dim=1)


def local_scores(rho,pairs):
    return torch.stack([sum(torch.trace(rho[a,q]@rho[b,q]).real for q in range(WIRES))/WIRES
                        for a,b in pairs])


def global_scores(states,pairs):
    return torch.stack([torch.vdot(states[a],states[b]).abs().square() for a,b in pairs])


def readout(raw,pairs,route):
    if route not in ("hs1","uncoupled_hs1","fidelity","uncoupled_fidelity"):
        raise ValueError(f"Unknown readout {route}.")
    s=dense_states(raw_angles(raw),with_cnots=not route.startswith("uncoupled"))
    if route.endswith("fidelity"):
        return global_scores(s,pairs)
    return local_scores(marginals(s),pairs)


def train_loss(student,teacher,pairs=NATIVE_EDGES):
    """Use raw four-row coordinates, detached teacher, and duplicate occurrence weights."""
    left=readout(student,pairs,"hs1")
    right=readout(teacher.detach(),pairs,"hs1")
    abs_error=(left-right).abs()
    clipped=abs_error.clamp_max(1.)
    huber=clipped.square()/2+abs_error-clipped
    return WEIGHT*huber.mean(),left,right


def ranks(values,tol=1e-12):
    seq=sorted(enumerate(values),key=lambda p:p[1])
    if not all(math.isfinite(x) for x in values):
        return None
    ranked=[0.]*len(seq)
    start=0
    while start<len(seq):
        limit=start+1
        while limit<len(seq) and seq[limit][1]-seq[start][1]<=tol:
            limit+=1
        average=((start+1)+limit)/2
        for i in range(start,limit):
            ranked[seq[i][0]]=average
        start=limit
    return ranked


def spearman(x,y):
    a,b=ranks(x),ranks(y)
    if a is None or b is None:
        return None
    aa=[v-math.fsum(a)/len(a) for v in a]
    bb=[v-math.fsum(b)/len(b) for v in b]
    den=math.sqrt(math.fsum(v*v for v in aa)*math.fsum(v*v for v in bb))
    return math.fsum(i*j for i,j in zip(aa,bb,strict=True))/den if den else None


def gate(results):
    ordered=("hs1","fidelity","uncoupled_hs1")
    vectors={key:[r["rho"][key] for r in results] for key in ordered}
    finite=len(results)==6 and all(type(v) in (int,float) and math.isfinite(v) for a in vectors.values() for v in a)
    live=len(results)==6 and all(r["weighted_student_derivative_l2"]>0 and
                                math.isfinite(r["weighted_student_derivative_l2"]) for r in results)
    means={k:math.fsum(v)/6 for k,v in vectors.items()} if finite else {}
    gain=means["hs1"]-means["fidelity"] if finite else None
    wins=sum(x>y for x,y in zip(vectors["hs1"],vectors["fidelity"],strict=True)) if finite else None
    meets_no_cnot=finite and means["hs1"]>=means["uncoupled_hs1"]
    return {"all_required_finite":finite,"live_weighted_raw_student_adjoint_all_six":live,
            "mean":means,"mean_gain_over_global_row_l2":gain,"strict_windows_won":wins,
            "meets_no_cnot_mean":meets_no_cnot,
            "advance":bool(finite and live and means["hs1"]>=means["fidelity"]+.05 and wins>=4 and meets_no_cnot)}
