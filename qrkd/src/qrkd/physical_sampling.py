"""Ideal count samplers for a local-Ry fidelity or first-wire HS gradient."""

from dataclasses import dataclass
from math import pi

import numpy as np


def state(theta):
    """Independent real basis simulator. theta is [row, block, qubit]."""
    rows, blocks, wires = theta.shape
    basis = np.arange(1 << wires)
    out = np.zeros((rows, len(basis)), dtype=np.float64)
    out[:, 0] = 1
    masks = 1 << np.arange(wires - 1, -1, -1)
    for block in range(blocks):
        for wire, mask in enumerate(masks):
            low = basis[basis & mask == 0]
            high = low | mask
            c = np.cos(theta[:, block, wire, None] / 2)
            s = np.sin(theta[:, block, wire, None] / 2)
            a, b = out[:, low], out[:, high]
            out[:, low], out[:, high] = c*a - s*b, s*a + c*b
        for control, target in zip(masks[:-1], masks[1:]):
            out = out[:, basis ^ np.where(basis & control, target, 0)]
    return out


def occurrences(angles, repetitions):
    circuit = np.repeat(np.asarray(angles, dtype=np.float64)[:, None], repetitions, axis=1)
    shifted = []
    for block in range(repetitions):
        for wire in range(circuit.shape[2]):
            variations = []
            for delta in (pi/2, -pi/2):
                altered = circuit.copy()
                altered[:, block, wire] += delta
                variations.append(state(altered))
            shifted.append(variations)
    return state(circuit), np.asarray(shifted)


def marginal(statevectors):
    """Exact X/Y/Z means on wire zero of the real state."""
    low, high = np.split(statevectors, 2, axis=-1)
    x = 2*np.sum(low*high, axis=-1)
    z = np.sum(low*low - high*high, axis=-1)
    return np.stack((x, np.zeros_like(x), z), axis=-1)


def _overlap(a, b):
    return np.sum(a*b, axis=-1)**2


@dataclass(frozen=True)
class ShotTape:
    method: str
    repetitions: int
    wires: int
    pair_rows: np.ndarray
    pair_inverse: np.ndarray
    pair_reversed: np.ndarray
    student: np.ndarray
    teacher: np.ndarray
    shifts: np.ndarray
    rows: int

    @property
    def self_mask(self):
        return self.pair_rows[:, 0] == self.pair_rows[:, 1]

    def settings(self, estimator):
        """Count physical settings, normalized to a full per-setting shot allocation."""
        if self.method == "fidelity":
            distinct = len(self.pair_rows) - int(self.self_mask.sum())
            return {"student": distinct*(1+4*self.repetitions*self.wires), "teacher":distinct}
        twin = int(self.self_mask.any())
        return {"student":3*self.rows*(1+2*self.repetitions*self.wires +
                                        ((1+twin) if estimator == "independent" else 0)),
                "teacher":3*self.rows*(1+(twin if estimator == "independent" else 0))}


def make_tape(student, teacher, ordered_pairs, method, repetitions):
    """Compress repeated symmetric settings while preserving every loss occurrence."""
    student, teacher = np.asarray(student), np.asarray(teacher)
    if student.ndim != 2 or student.shape != teacher.shape or not np.isfinite([student,teacher]).all():
        raise ValueError("Provide aligned finite [row,wire] angle arrays.")
    pairs = np.asarray(ordered_pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or pairs.dtype.kind not in "iu":
        raise ValueError("Provide a nonempty integer pair matrix.")
    if pairs.min() < 0 or pairs.max() >= len(student):
        raise IndexError("Pair references a missing semantic row.")
    if method not in ("fidelity","first_wire_hs") or repetitions < 1:
        raise ValueError("Unknown circuit or measurement.")
    pair_rows, inverse = np.unique(np.sort(pairs,axis=1),axis=0,return_inverse=True)
    a, b = pair_rows.T
    s, shifted = occurrences(student,repetitions)
    t = state(np.repeat(np.asarray(teacher,dtype=np.float64)[:,None], repetitions, axis=1))
    if method == "fidelity":
        p, q = _overlap(s[a],s[b]), _overlap(t[a],t[b])
        shift = np.stack((_overlap(shifted[:,:,a],s[b]), _overlap(shifted[:,:,b],s[a])))
        p[a==b], q[a==b] = 1,1
        shift[...,a==b] = 0
    else:
        p,q,shift = marginal(s),marginal(t),marginal(shifted)
    return ShotTape(method,repetitions,student.shape[1],pair_rows,inverse,pairs[:,0]>pairs[:,1],p,q,shift,len(student))


def means(rng, expectation, shots, replicas, *, gaussian=False, signed=False):
    """Binomial sample means or a classical conditional moment-matched control."""
    probability = (expectation+1)/2 if signed else expectation
    p = np.clip(probability,0,1)
    size = (replicas,*p.shape)
    if gaussian:
        r = rng.normal(p,np.sqrt(p*(1-p)/shots),size=size)
    else:
        r = rng.binomial(shots,p,size=size)/shots
    return r*2-1 if signed else r


def _fidelity_derivative(tape, means_shifted):
    count = len(means_shifted)
    diff = (means_shifted[:,:,:,0] - means_shifted[:,:,:,1])/2
    return diff.reshape(count,2,tape.repetitions,tape.wires,-1).sum(2).transpose(0,3,1,2)


def _pauli_derivative(tape, means_shifted, opposite):
    count = len(means_shifted)
    diff = (means_shifted[:,:,0] - means_shifted[:,:,1])/2
    ds = diff.reshape(count,tape.repetitions,tape.wires,tape.rows,3).sum(1).transpose(0,2,1,3)
    a,b = tape.pair_rows.T
    da = np.einsum("rpwc,rpc->rpw",ds[:,a],opposite[:,b])/2
    db = np.einsum("rpwc,rpc->rpw",ds[:,b],opposite[:,a])/2
    return np.stack((da,db),axis=2)


def _project(tape, observations, twin=None):
    a,b = tape.pair_rows.T
    right = observations[:,b]
    if twin is not None and tape.self_mask.any():
        right = np.where(tape.self_mask[None,:,None],twin[:,b],right)
    return .5+.5*np.einsum("rpc,rpc->rp",observations[:,a],right)


def _view(tape, student, teacher, derivative, residual, loss):
    inverse = tape.pair_inverse
    gradient = np.zeros((len(student),tape.rows,tape.wires))
    cotangent = (residual / len(inverse))[:,inverse]
    draws = np.arange(len(student))[:,None]
    for endpoint in (0,1):
        unique = tape.pair_rows[:,endpoint][inverse]
        np.add.at(gradient, (draws,unique[None]),cotangent[...,None]*derivative[:,inverse,endpoint])
    permuted = derivative[:,inverse]
    permuted[:,tape.pair_reversed] = permuted[:,tape.pair_reversed,::-1]
    return {"student":student[:,inverse],"teacher":teacher[:,inverse],
            "pair_gradient":permuted,"gradient":gradient,"loss":loss[:,inverse].mean(1)}


def huber(r):
    a = np.abs(r)
    return np.where(a<=1,.5*r*r,a-.5)


def exact(tape):
    if tape.method == "fidelity":
        s,t = tape.student[None],tape.teacher[None]
        derivative = _fidelity_derivative(tape,tape.shifts[None])
    else:
        s,t = _project(tape,tape.student[None]),_project(tape,tape.teacher[None])
        derivative = _pauli_derivative(tape,tape.shifts[None],tape.student[None])
    residual = s-t
    return _view(tape,s,t,derivative,np.clip(residual,-1,1),huber(residual))


def sample(tape, rng, q, replicas, *, gaussian=False, shared_teacher=False):
    """Use the same residual blocks for both estimators at the given budget.

    The independent projected estimator additionally measures its opposite endpoint
    block once per row. Self-pairs use independent twins for unbiased squares.
    """
    if q < 2 or q % 2 or replicas < 1:
        raise ValueError("Use positive replicas and an even shot allocation of at least two.")
    projected = tape.method == "first_wire_hs"
    def draw(p, shots=q, count=replicas):
        return means(rng,p,shots,count,gaussian=gaussian,signed=projected)
    def freeze(p):
        target = draw(p,q//2,1 if shared_teacher else replicas)
        return np.broadcast_to(target,(replicas,*target.shape[1:]))
    a,b = draw(tape.student,q//2),draw(tape.student,q//2)
    c,d = freeze(tape.teacher),freeze(tape.teacher)
    shifts = draw(tape.shifts)
    if projected:
        pooled_student,pooled_teacher = (a+b)/2,(c+d)/2
        plug_s,plug_t = _project(tape,pooled_student),_project(tape,pooled_teacher)
        plug_d = _pauli_derivative(tape,shifts,pooled_student)
        indep_d = _pauli_derivative(tape,shifts,draw(tape.student))
        if tape.self_mask.any():
            a2,b2 = draw(tape.student,q//2),draw(tape.student,q//2)
            c2,d2 = freeze(tape.teacher),freeze(tape.teacher)
        else:
            a2,b2,c2,d2 = None,None,None,None
        ak,bk = _project(tape,a,a2),_project(tape,b,b2)
        ck,dk = _project(tape,c,c2),_project(tape,d,d2)
    else:
        plug_s,plug_t = (a+b)/2,(c+d)/2
        plug_d = indep_d = _fidelity_derivative(tape,shifts)
        ak,bk,ck,dk = a,b,c,d
    plugin_r = plug_s-plug_t
    r1,r2 = ak-ck,bk-dk
    return {
        "plug_in":_view(tape,plug_s,plug_t,plug_d,np.clip(plugin_r,-1,1),huber(plugin_r)),
        "independent":_view(tape,(ak+bk)/2,(ck+dk)/2,indep_d,(r1+r2)/2,.5*r1*r2),
        "plugin_clipped_fraction":float(np.mean(np.abs(plugin_r)>1)),
    }
