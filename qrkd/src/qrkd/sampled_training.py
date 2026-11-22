"""Sampled first-wire observations and their VJP for a live student feature graph."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch

from . import physical_sampling as shot


def make_seed(*items):
    payload = json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def grouped_angles(rows):
    if rows.ndim != 2 or rows.shape[1] % 4 or rows.shape[1] < 4:
        raise ValueError("Expected [row, feature] with a positive multiple of four features.")
    return rows.reshape(len(rows), -1, 4).sum(1)


@dataclass(frozen=True)
class CachedTeacher:
    key: tuple
    probabilities: np.ndarray
    halves: tuple


@dataclass(frozen=True)
class SampledRelation:
    loss: float
    gradient: np.ndarray
    student_values: np.ndarray
    teacher_values: np.ndarray
    source_angles: np.ndarray


def _halves(rng, expectation, q, gaussian, twin):
    def draw():
        return shot.means(rng, expectation, q//2, 1, gaussian=gaussian, signed=True)
    return (draw(), draw(), draw(), draw()) if twin else (draw(), draw(), None, None)


def measure(tape, *, q, gaussian, student_seed, teacher_seed, key, cached_teacher=None, source_angles):
    """Sample independent products. Keep row sharing, and charge only new blocks."""
    if tape.method != "first_wire_hs" or tape.repetitions != 1 or q < 2 or q % 2:
        raise ValueError("Expected the first-wire R1 tape and even q>=2.")
    has_self = tape.self_mask.any()
    if cached_teacher is None:
        trng = np.random.default_rng(teacher_seed)
        cached_teacher = CachedTeacher(key, tape.teacher.copy(), _halves(trng, tape.teacher, q, gaussian, has_self))
        teacher_settings = tape.settings("independent")["teacher"]
    else:
        if cached_teacher.key != key or not np.array_equal(cached_teacher.probabilities, tape.teacher):
            raise ValueError("Teacher measurement reuse requires an identical semantic role and circuit.")
        teacher_settings = 0
    srng = np.random.default_rng(student_seed)
    a, b, at, bt = _halves(srng, tape.student, q, gaussian, has_self)
    c, d, ct, dt = cached_teacher.halves
    s1,s2 = shot._project(tape,a,at),shot._project(tape,b,bt)
    t1,t2 = shot._project(tape,c,ct),shot._project(tape,d,dt)
    shifted = shot.means(srng,tape.shifts,q,1,gaussian=gaussian,signed=True)
    opposite = shot.means(srng,tape.student,q,1,gaussian=gaussian,signed=True)
    derivative = shot._pauli_derivative(tape,shifted,opposite)
    first,second = s1-t1,s2-t2
    snapshot = shot._view(tape,(s1+s2)/2,(t1+t2)/2,derivative,(first+second)/2,.5*first*second)
    measured = SampledRelation(float(snapshot["loss"][0]),snapshot["gradient"][0],
                              snapshot["student"][0],snapshot["teacher"][0],source_angles.copy())
    return measured,cached_teacher,tape.settings("independent")["student"],teacher_settings


def connect(angle, measured):
    """Use a measured first-order derivative as the cotangent of live grouped angles."""
    if not angle.requires_grad or tuple(angle.shape) != measured.gradient.shape:
        raise ValueError("Expected live angles matching the measured row and wire order.")
    gradient = torch.as_tensor(measured.gradient, dtype=angle.dtype, device=angle.device)
    return angle.new_tensor(measured.loss) + torch.sum((angle-angle.detach())*gradient)


class Sampler:
    def __init__(self, q, law, reuse="none"):
        if law not in ("physical","gaussian") or reuse not in ("none","target","both"):
            raise ValueError("Unknown sampling law or reuse policy.")
        self.q, self.law, self.reuse = q, law, reuse
        self.teacher_cache = None
        self.student_cache = None

    def forward(self, student, teacher, pairs, *, key, student_seed, teacher_seed):
        if teacher.requires_grad or not student.requires_grad:
            raise ValueError("The student graph must stay connected and the teacher detached.")
        positions,inverse = torch.unique(pairs.reshape(-1), sorted=True, return_inverse=True)
        compact = inverse.reshape(-1,2).numpy()
        s = grouped_angles(student.index_select(0,positions))
        t = grouped_angles(teacher.index_select(0,positions))
        raw = s.detach().numpy()
        identity = tuple(key) + (self.law,self.q,tuple(positions.tolist()),pairs.numpy().tobytes().hex(),
                                 hashlib.sha256(t.detach().numpy().tobytes()).hexdigest())
        s_count,t_count = 0,0
        if self.reuse=="both" and self.student_cache is not None and self.student_cache[0]==identity:
            measured = self.student_cache[1]
            status = "teacher_and_student_stale"
        else:
            cached = self.teacher_cache
            if self.reuse=="none" or cached is None or cached.key!=identity:
                cached = None
            tape = shot.make_tape(raw,t.detach().numpy(),compact,"first_wire_hs",1)
            measured, teacher_block, s_count, t_count = measure(
                tape,q=self.q,gaussian=self.law=="gaussian",student_seed=student_seed,teacher_seed=teacher_seed,
                key=identity,cached_teacher=cached,source_angles=raw)
            status = "target_hit" if cached is not None else "cold"
            if self.reuse!="none":
                self.teacher_cache = teacher_block
            if self.reuse=="both":
                self.student_cache = (identity,measured)
        return connect(s,measured), {
            "student_settings":s_count,"teacher_settings":t_count,"q":self.q,"reuse":status,
            "modeled_shots":self.q*(s_count+t_count) if self.law=="physical" else 0,
            "gaussian_equivalent_shots":self.q*(s_count+t_count) if self.law=="gaussian" else 0,
            "angle_drift_l2":float(np.linalg.norm(raw-measured.source_angles)),
            "student_min":float(measured.student_values.min()),"student_max":float(measured.student_values.max()),
            "teacher_min":float(measured.teacher_values.min()),"teacher_max":float(measured.teacher_values.max()),
        }
