"""Independent source reconciliation and ideal occurrence-shift fixture."""

from collections import Counter
from dataclasses import asdict
from itertools import combinations
import json
import math
from pathlib import Path

import torch

from qrkd import baselines, dense, numerics, resource_cost as cost
from qrkd.cli import sha256


ROOT = Path(__file__).resolve().parents[3]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def identity(path):
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def verified_files(artifact_root, run_id, names):
    receipt_path = ROOT / f"research/evidence/retained/{run_id}.json"
    receipt = read_json(receipt_path)
    root = artifact_root / run_id
    files = {}
    for name in names:
        path = root / name
        require(identity(path) == receipt["files"][name], f"Retained {run_id}/{name} identity differs")
        files[name] = path
    return files


def check_dense_metadata(pair_rows, metadata):
    inventory = cost.pair_inventory(pair_rows, metadata["bank_rows"])
    dtype_bytes = {"torch.float32": 4, "torch.float64": 8}[metadata["dtype"]]
    expected = cost.dense_work_counts(
        inventory, n_qubits=metadata["n_qubits"], repetitions=metadata["repetitions"],
        feature_width=metadata["feature_width"], element_bytes=dtype_bytes,
    )
    dense_fields = (
        "encoded_distinct_rows", "pair_occurrences", "angle_sum_additions",
        "logical_grouped_ry_gates", "logical_cnot_gates", "one_final_state_batch_bytes",
        "batch_staircase_permutations", "shots",
    )
    if metadata["backend"] == dense.BACKEND:
        for name in dense_fields:
            require(metadata.get(name) == expected[name], f"Dense count mismatch: {name}")
    else:
        require(metadata["encoded_distinct_rows"] == expected["encoded_distinct_rows"]
                and metadata["pair_occurrences"] == expected["pair_occurrences"] and metadata["shots"] == 0,
                "MPS pair/endpoint metadata disagrees")
        n = metadata["n_qubits"]
        crossing_limit = metadata["repetitions"] - int(
            metadata["measurement"] == "fidelity" and not metadata["final_entangler_retained"]
        )
        caps = [2**min(crossing_limit, cut, n - cut) for cut in range(1, n)]
        bonds = metadata["allocated_internal_bonds"]
        require(len(bonds) == len(caps) and all(a <= b for a, b in zip(bonds, caps)),
                "MPS actual interior bonds exceed shape bound")
        expected_sites = dtype_bytes * inventory.distinct_endpoint_rows * sum(
            math.prod(site) for site in metadata["actual_site_shapes_lpr"]
        )
        require(metadata["site_tensor_logical_bytes"] == expected_sites, "MPS site payload byte ledger differs")
    return {"inventory": {**asdict(inventory), "endpoint_occurrences": inventory.endpoint_occurrences},
            "expected_dense_counts": expected}


def accepted_records(artifact_root, config):
    source_runs = {}
    selected = {}
    for role, key in (("cpu_primary", "accepted_cpu_run"), ("cuda", "accepted_cuda_run"),
                      ("cpu_replay", "accepted_replay")):
        run_id = config[key]
        files = verified_files(artifact_root, run_id, ("manifest.json", "train.jsonl", "resolved_config.json", "teacher.pt"))
        report = read_json(files["manifest.json"])
        run_config = read_json(files["resolved_config.json"])
        require(report["exit_code"] == 0, f"{run_id} was not a successful recorded run")
        steps = [json.loads(line) for line in files["train.jsonl"].read_text(encoding="utf-8").splitlines()]
        stage_time = report["details"]["train_elapsed_seconds_including_checkpoints"]
        source_runs[role] = {
            "run_id": run_id, "files": {name: identity(path) for name, path in files.items()},
            "status": report["status"], "original_code": report["code"], "device_ordinal": role,
            "reported_cu_allocator": report["details"].get("cuda"),
            "reported_whole_process_rss": report["peak_cpu_resident_memory"],
            "reported_process_wall": report["wall_seconds"], "reported_process_cpu": report["cpu_seconds"],
            "train_elapsed_includes_checkpoints": stage_time,
            "sum_step_intervals": math.fsum(row["wall_seconds"] for row in steps),
            "interval_residual_scope": "train elapsed minus sum step intervals includes checkpointing/logging and outside-step work",
            "steps": [],
        }
        source_runs[role]["elapsed_minus_step_sum"] = stage_time - source_runs[role]["sum_step_intervals"]
        for step in steps:
            intermediate = {}
            for role_side in ("student", "teacher"):
                metadata = step["relation_metadata"]
                rows = metadata[f"{role_side}_indices"]
                intermediate[role_side] = check_dense_metadata(rows, metadata[role_side])
                require(rows == step["draw"]["quantum"], "Archived pair layout disagrees with draw")
            batch_bytes = step["examples"] * 28 * 28
            source_runs[role]["steps"].append({
                "step": step["step"], "ids": step["ids"], "examples": step["examples"],
                "step_wall_with_native_synchronization_boundary": step["wall_seconds"],
                "rkd_distance_tuple_occurrences": len(step["draw"]["distance"]),
                "rkd_angle_tuple_occurrences": len(step["draw"]["angle"]),
                "intermediate": intermediate, "terms": step["terms"],
                "static_training_model_call_counts": {"teacher_forward": 1, "student_forward": 1,
                                                      "student_backward": 1, "optimizer_step": 1},
                "visible_sync_and_transfer_sites": {
                    "explicit_cuda_synchronize_calls_from_trainer_source": 2 if role == "cuda" else 0,
                    "host_batch_uint8_image_bytes": batch_bytes,
                    "logical_target_float32_image_bytes": batch_bytes * 4,
                    "logical_target_int64_label_bytes": step["examples"] * 8,
                    "paired_index_tolist_elements": 4 * len(step["draw"]["quantum"]),
                    "logged_scalar_loss_term_and_correctness_reads": len(step["terms"]) + 2,
                    "physical_transfer_bytes": None,
                    "implicit_torch_sync_calls": None,
                }
            })
        if role == "cpu_primary":
            selected = {"step": steps[config["benchmark_batch_index"]], "config": run_config,
                        "teacher": files["teacher.pt"]}

    main = {step["step"]: step for step in source_runs["cpu_primary"]["steps"]}
    replay = source_runs["cpu_replay"]["steps"]
    require(all({k: v for k, v in main[item["step"]].items() if "wall" not in k}
                == {k: v for k, v in item.items() if "wall" not in k} for item in replay),
            "CPU replay step counts or numerical receipts changed")
    instrument = verified_files(artifact_root, config["accepted_instrumentation"], ("manifest.json", "smoke_results.json"))
    prior = read_json(instrument["manifest.json"])
    require(prior["replay"]["numerical_result_sha256_matches"], "Accepted foundational replay lacks its matching hash")
    source_runs["exp001_cpu_replay"] = {"run_id": config["accepted_instrumentation"],
                                      "artifact_identity": {key: identity(path) for key, path in instrument.items()},
                                      "observed_resources": prior["resources"], "replay": prior["replay"]}
    return source_runs, selected


def enumerate_settings(circuit, pairs, policy):
    """Enumerate logical estimator requests without invoking any device."""
    ledger = Counter()
    if circuit.readout == "overlap":
        selected = [pair for pair in pairs if pair[0] != pair[1]]
        if policy == "symmetric":
            selected = sorted({tuple(sorted(pair)) for pair in selected})
        for _pair in selected:
            ledger["student_forward"] += 1
            ledger["teacher"] += 1
            for _endpoint in _pair:
                for _block in range(circuit.repetitions):
                    for _gate in range(circuit.angle_coordinates):
                        for _sign in (-1, 1):
                            ledger["student_shifted"] += 1
    else:
        for _row in sorted({index for pair in pairs for index in pair}):
            for _basis in ("X", "Y", "Z"):
                ledger["student_forward"] += 1
                ledger["student_independent_endpoint"] += 1
                ledger["teacher"] += 1
                for _block in range(circuit.repetitions):
                    for _gate in range(circuit.angle_coordinates):
                        for _sign in (-1, 1):
                            ledger["student_shifted"] += 1
    return {"student": sum(value for label, value in ledger.items() if label.startswith("student")),
            "teacher": ledger["teacher"], "components": dict(ledger)}


def schedule_examples(config, selected_pairs, bank_rows):
    d1_path = ROOT / "workstreams/reproduction/ext001_check/observations.json"
    retained_d1 = read_json(d1_path)["settings"]
    d1_config = read_json(ROOT / "configs/experiments/ext_registry_v1.json")
    count = d1_config["development"]["batch_size"]
    base = [
        ("TRAIN-S02-symmetric", cost.Circuit(4, 2, 1, "overlap"), selected_pairs, bank_rows, "symmetric", None),
        ("TRAIN-S02-occurrence", cost.Circuit(4, 2, 1, "overlap"), selected_pairs, bank_rows, "per_occurrence", None),
        ("D1-YZ2-fidelity", cost.Circuit(4, 2, 2, "overlap"), list(combinations(range(count), 2)),
         count, "symmetric", retained_d1["fidelity"]),
        ("D1-YZ2-projected", cost.Circuit(4, 2, 2, "projected_xyz_d1"),
         list(combinations(range(count), 2)), count, "symmetric", retained_d1["projected"]),
    ]
    result = {"retained_d1_arithmetic_identity": identity(d1_path), "schedules": {}}
    require(config["shots_per_setting"] == d1_config["development"]["shot_counts"], "D1 shot grid differs")
    for name, circuit, pairs, size, policy, d1 in base:
        inventory = cost.pair_inventory(pairs, size)
        enumerated = enumerate_settings(circuit, pairs, policy)
        shots = {}
        for count in config["shots_per_setting"]:
            model = cost.shift_schedule(circuit, inventory, count, overlap_pair_policy=policy)
            require((model.student_settings, model.teacher_target_settings)
                    == (enumerated["student"], enumerated["teacher"]), "Scheduling loop and formula disagree")
            scenarios = {
                item["name"]: cost.scenario(model, **{key: item[key] for key in ("students", "steps_each", "teacher_builds")},
                                             serial_shot_us=tuple(config["illustrative_serial_service_us"]))
                for item in config["cost_scenarios"]
            }
            if d1 is not None:
                require((model.student_settings, model.teacher_target_settings)
                        == (d1["student"], d1["teacher"]), "D1 setting receipt differs")
                require(scenarios["one_step_cold"]["total"]["shots"] == d1["cold_shots"][str(count)],
                        "D1 cold shot total differs")
                if count == 64:
                    require(math.isclose(
                        scenarios["ten_same_batch_reuse"]["amortized_per_student_step"]["shots"],
                        d1["ten_step_shots_per_step_at_64"], rel_tol=0, abs_tol=1e-8,
                    ), "D1 ten-step receipt differs")
            shots[str(count)] = {"counts": cost.schedule_record(model), "scenarios": scenarios}
        result["schedules"][name] = {"independent_enumeration": enumerated, "shot_grid": shots}
    return result


def ideal_branch(coordinates, shift=None):
    angles = [math.fsum(coordinates[wire::2]) for wire in range(2)]
    state = numerics.zero_state(2)
    for repetition in range(2):
        for wire, angle in enumerate(angles):
            if shift is not None and shift[:2] == (repetition, wire):
                angle += shift[2]
            state = numerics.apply_ry(state, wire, angle)
        if repetition == 0:
            state = numerics.apply_cnot(state, 0, 1)
    return state


def return_probability(left, right):
    # This is the ideal success probability of applying the inverse of right.
    return float(abs(sum(a.conjugate() * b for a, b in zip(left, right)))**2)


def check_gradient(config):
    fixture = config["derivative_fixture"]
    freqs = fixture["ordered_pairs"]
    features = torch.tensor(fixture["student"], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor(fixture["teacher"], dtype=torch.float64)
    pairs = torch.tensor(freqs, dtype=torch.long)
    spec = dense.KernelSpec(2, 2, "fidelity")
    refs = dense.pair_values(teacher, pairs, spec).values
    predicts = dense.pair_values(features, pairs, spec).values
    loss = baselines.relation_loss(predicts, refs, delta=1.0)
    live = torch.autograd.grad(loss, features)[0]
    expected = torch.zeros_like(live)
    bank = [ideal_branch(row) for row in fixture["student"]]
    targets = [ideal_branch(row) for row in fixture["teacher"]]
    executed = Counter()
    kernel_values = []
    for left, right in freqs:
        if left == right:
            kernel_values.append(1.0)
            continue
        student_value = return_probability(bank[left], bank[right])
        teacher_value = return_probability(targets[left], targets[right])
        kernel_values.append(student_value)
        cotangent = max(-1.0, min(1.0, student_value - teacher_value)) / len(freqs)
        executed.update(("student_forward", "teacher"))
        for slot, row in enumerate((left, right)):
            for repetition in range(2):
                for wire in range(2):
                    pos = ideal_branch(fixture["student"][row], (repetition, wire, math.pi / 2))
                    neg = ideal_branch(fixture["student"][row], (repetition, wire, -math.pi / 2))
                    if slot == 0:
                        derivative = (return_probability(pos, bank[right]) - return_probability(neg, bank[right])) / 2
                    else:
                        derivative = (return_probability(bank[left], pos) - return_probability(bank[left], neg)) / 2
                    executed["student_shifted"] += 2
                    # Every raw coordinate in this interleaved sum gets the same gate derivative.
                    expected[row, wire::2] += cotangent * derivative
    error = (expected - live).abs().max().item()
    value_error = (torch.tensor(kernel_values, dtype=features.dtype) - predicts).abs().max().item()
    require(max(error, value_error) <= fixture["absolute_tolerance"], "Occurrence shifts and accepted live Huber VJP disagree")
    model = cost.shift_schedule(cost.Circuit(2, 2, 1, "overlap"), cost.pair_inventory(freqs, len(bank)),
                                64, overlap_pair_policy="per_occurrence")
    for key, value in (("student_forward", model.student_loss_forward_settings),
                       ("student_shifted", model.student_shifted_settings), ("teacher", model.teacher_target_settings)):
        require(executed[key] == value, "Ideal executable fixture schedule counts disagree")
    a = math.pi / 6
    function = lambda x, y: math.cos((x + y) / 2)**2
    exact_tied = -math.sin(2 * a)
    bad_tied = (function(a + math.pi / 2, a + math.pi / 2) - function(a - math.pi / 2, a - math.pi / 2)) / 2
    require(abs(exact_tied - bad_tied) > 0.8, "Wrong simultaneous shift negative control failed")
    return {"ideal_calls": dict(executed), "kernel_max_abs_error": value_error,
            "ideal_shift_vs_live_huber_vjp_max_abs_error": error,
            "live_vjp": live.tolist(), "ideal_occurrence_shift_vjp": expected.tolist(),
            "simultaneous_shift_negative_control": {"true_derivative": exact_tied, "invalid_two_call_value": bad_tied}}
