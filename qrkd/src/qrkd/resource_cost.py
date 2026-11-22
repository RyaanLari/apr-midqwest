"""Transparent counts for declared overlap and projected parameter-shift schedules.

These are logical operations and payload scenarios. Device runtimes, transport
overheads and native gate reductions require separate evidence.
"""

from dataclasses import asdict, dataclass
import math


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class PairInventory:
    bank_rows: int
    occurrences: int
    ordered_unique: int
    unordered_nonself_unique: int
    diagonal_occurrences: int
    distinct_endpoint_rows: int

    @property
    def endpoint_occurrences(self):
        return 2 * self.occurrences


def pair_inventory(pairs, bank_rows: int) -> PairInventory:
    """Count actual pair occurrences separately from reusable endpoints."""
    if type(bank_rows) is not int or bank_rows < 0:
        raise ValueError("bank_rows must be a nonnegative integer")
    ordered, canonical, endpoints = set(), set(), set()
    count = diagonal = 0
    for left, right in pairs:
        if any(type(index) is not int or not 0 <= index < bank_rows for index in (left, right)):
            raise ValueError("Pair index outside declared bank")
        count += 1
        ordered.add((left, right))
        endpoints.update((left, right))
        if left == right:
            diagonal += 1
        else:
            canonical.add(tuple(sorted((left, right))))
    return PairInventory(bank_rows, count, len(ordered), len(canonical), diagonal, len(endpoints))


@dataclass(frozen=True)
class Circuit:
    n_qubits: int
    repetitions: int
    channels_per_wire: int
    readout: str

    def __post_init__(self):
        for name in ("n_qubits", "repetitions", "channels_per_wire"):
            _positive(getattr(self, name), name)
        if self.readout not in {"overlap", "projected_xyz_d1"}:
            raise ValueError("Use overlap or projected_xyz_d1 readout")

    @property
    def angle_coordinates(self):
        return self.n_qubits * self.channels_per_wire

    @property
    def rotation_occurrences(self):
        return self.angle_coordinates * self.repetitions

    @property
    def staircase_cnot_per_branch(self):
        return (self.repetitions - (self.readout == "overlap")) * (self.n_qubits - 1)


@dataclass(frozen=True)
class ShiftSchedule:
    circuit: Circuit
    pairs: PairInventory
    shots_per_setting: int
    student_loss_forward_settings: int
    student_independent_endpoint_settings: int
    student_shifted_settings: int
    teacher_target_settings: int
    overlap_pair_policy: str

    @property
    def student_settings(self):
        return (self.student_loss_forward_settings + self.student_independent_endpoint_settings
                + self.student_shifted_settings)

    @property
    def templates(self):
        return 0 if not (self.student_settings or self.teacher_target_settings) else (
            1 if self.circuit.readout == "overlap" else 3
        )

    def budget(self, settings):
        """Uniform-shot budget; a circuit setting is a bound template and a sample block."""
        if type(settings) is not int or settings < 0:
            raise ValueError("settings must be a nonnegative integer")
        overlap = self.circuit.readout == "overlap"
        if not overlap and settings % 3:
            raise ValueError("Projected settings must be complete balanced XYZ blocks")
        branches = 2 if overlap else 1
        shots = settings * self.shots_per_setting
        rotations = branches * self.circuit.rotation_occurrences
        cnots = branches * self.circuit.staircase_cnot_per_branch
        return {
            "settings": settings, "shots": shots, "register_initializations": shots,
            "branches_or_inverse_branches": shots * branches,
            "logical_ry_or_rz_instances": shots * rotations,
            "logical_cnot_instances": shots * cnots,
            # D1 XYZ settings use balanced all-X, all-Y and all-Z blocks. Basis
            # changes are H, Sdg+H and identity respectively.
            "logical_measurement_basis_gate_instances": shots * (0 if overlap else self.circuit.n_qubits),
            "bound_angle_payload_bytes_fp64": settings * rotations * 8,
            "packed_return_bitstring_payload_bytes": shots * ((self.circuit.n_qubits + 7) // 8),
        }


def shift_schedule(circuit, pairs, shots_per_setting: int, *, overlap_pair_policy: str = "symmetric") -> ShiftSchedule:
    """One two-sided derivative for each separately shiftable gate occurrence.

    Fidelity is an overlap-return experiment, with shared final staircase
    cancelled and known diagonals filled classically. Projected D1 uses the
    registered off-diagonal estimator's independent residual and endpoint
    blocks. These counts do not imply a sufficient number of shots.
    """
    _positive(shots_per_setting, "shots_per_setting")
    if overlap_pair_policy not in {"symmetric", "per_occurrence"}:
        raise ValueError("Unknown overlap pair policy")
    occurrence = circuit.rotation_occurrences
    if circuit.readout == "overlap":
        count = (pairs.unordered_nonself_unique if overlap_pair_policy == "symmetric"
                 else pairs.occurrences - pairs.diagonal_occurrences)
        return ShiftSchedule(circuit, pairs, shots_per_setting, count, 0, count * 4 * occurrence, count,
                             overlap_pair_policy)
    if pairs.diagonal_occurrences or pairs.occurrences != pairs.unordered_nonself_unique:
        raise ValueError("Projected D1 requires distinct unordered off-diagonal pairs")
    settings = 3 * pairs.distinct_endpoint_rows
    return ShiftSchedule(circuit, pairs, shots_per_setting, settings, settings, 2 * occurrence * settings, settings,
                         "endpoint_measurement_reuse")


def scenario(schedule: ShiftSchedule, *, students: int, steps_each: int, teacher_builds: int,
             serial_shot_us: tuple[float, ...] = ()) -> dict:
    """Count total and amortized work for a constant-shape repeated workload.

    Cache eligibility is external. teacher_builds counts actually valid
    frozen-target materializations across these student runs. Serial shot
    durations, if supplied, are hypothetical isolated service durations.
    """
    _positive(students, "students")
    _positive(steps_each, "steps_each")
    steps = students * steps_each
    if type(teacher_builds) is not int or not 0 <= teacher_builds <= steps:
        raise ValueError("teacher_builds must be between zero and total student steps")
    if any(not math.isfinite(value) or value <= 0 for value in serial_shot_us):
        raise ValueError("Serial shot durations must be finite and positive")
    student = schedule.budget(schedule.student_settings * steps)
    teacher = schedule.budget(schedule.teacher_target_settings * teacher_builds)
    combined = {key: student[key] + teacher[key] for key in student}
    return {
        "students": students, "steps_each": steps_each, "student_optimizer_steps": steps,
        "teacher_target_materializations": teacher_builds, "parameterized_templates_if_compiled_once": schedule.templates,
        "student": student, "teacher": teacher, "total": combined,
        "amortized_per_student_step": {key: value / steps for key, value in combined.items()},
        "hypothetical_serial_shot_only_seconds": [
            {"microseconds_per_shot": rate, "seconds": combined["shots"] * rate / 1_000_000}
            for rate in serial_shot_us
        ],
        "physical_execution_seconds": None, "compile_queue_transfer_and_control_seconds": None,
    }


def schedule_record(schedule):
    """Resolve fields and the exact measurement-assumption scope for reporting."""
    result = asdict(schedule)
    result["pairs"]["endpoint_occurrences"] = schedule.pairs.endpoint_occurrences
    result["angle_labels_per_branch"] = schedule.circuit.angle_coordinates
    result["rotation_occurrences_per_branch"] = schedule.circuit.rotation_occurrences
    result["cnot_per_branch_after_declared_cancellation"] = schedule.circuit.staircase_cnot_per_branch
    result["student"] = schedule.budget(schedule.student_settings)
    result["cold_teacher"] = schedule.budget(schedule.teacher_target_settings)
    return result


def dense_work_counts(pairs, *, n_qubits, repetitions, feature_width, element_bytes):
    """Independent structural operation counts for the accepted dense backend."""
    for name, value in (("n_qubits", n_qubits), ("repetitions", repetitions),
                        ("feature_width", feature_width), ("element_bytes", element_bytes)):
        _positive(value, name)
    if feature_width % n_qubits:
        raise ValueError("The accepted Ry grouping needs feature width divisible by n_qubits")
    endpoints = pairs.distinct_endpoint_rows
    return {
        "encoded_distinct_rows": endpoints, "pair_occurrences": pairs.occurrences,
        "angle_sum_additions": endpoints * (feature_width - n_qubits),
        "distinct_grouped_angle_labels": endpoints * n_qubits,
        "ungrouped_rotation_occurrences": endpoints * feature_width * repetitions,
        "logical_grouped_ry_gates": endpoints * n_qubits * repetitions,
        "logical_cnot_gates": endpoints * (n_qubits - 1) * repetitions,
        "one_final_state_batch_bytes": endpoints * (1 << n_qubits) * element_bytes,
        "batch_staircase_permutations": repetitions if endpoints and n_qubits > 1 else 0,
        "shots": 0,
    }
