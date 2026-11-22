"""Non-production C03 numeric fixture on real corrected WikiText-2 fit windows."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env_key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[0:0] = [str(ROOT / "src"), str(HERE), str(ROOT / "scripts")]

import torch
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel

from qrkd import baselines, features
from qrkd.cli import sha256
from qrkd.comparative_design import digest, resolve_trial, seed_for
from qrkd.comparative_language import load_lane, schedule_for
from qrkd.comparative_language_train import _banks, _hidden, _semantic_terms
from qrkd.comparative_vision import bind_cpu, read_json, write_json
from qrkd.language_training import _eligible_positions, collate
from qrkd.training import freeze_teacher, model_digest
from run_comparative_language import initialized_student

from controls import (CONTROL_NAMES, PairTape, canonical_teacher_vector, fit_targets, student_relation_values,
                      target_for)
from run import covariance_probe
from vision import checked, independent_r1, resolve_domain


CPU = torch.device("cpu")


def bound_recipe(project, cfg, generic):
    stage = cfg["reference_stage"]
    reference = checked(ROOT / stage["path"], stage["sha256"])
    if (reference["selection"] is not None or reference["completed_jobs"] != stage["terminal_jobs"]
            or reference["registered_c01_jobs"] != stage["registered_jobs"]):
        raise ValueError("The fixed historical staged reference cannot supply a production language selection")
    try:
        resolve_domain(ROOT, project, generic, "wikitext2")
    except ValueError as error:
        if not str(error).startswith("WikiText-2 remains guarded"):
            raise
    else:
        raise RuntimeError("Production C03 language selection must remain gated")
    registration = checked(ROOT / generic["base_registration"]["path"], generic["base_registration"]["sha256"])
    design = read_json(ROOT / registration["design_path"])
    anchor = cfg["diagnostic"]
    trial = resolve_trial(design["trial_policy"], "nonproduction_fit_fixture", "no_selection", anchor["family"],
                          anchor["fixed_slot"], cfg["input"]["base_paired_seed"])
    if (trial.temperature, trial.beta, trial.relation_coefficient, trial.scale) != (
            anchor["T"], anchor["beta"], anchor["relation_coefficient"], anchor["scale"]):
        raise ValueError("The already-executed fixture anchor differs from its preregistered BASE slot")
    native = registration["native_training"]["language"]
    if (native["train_context"], native["train_stride"], native["logical_rows"]) != (
            cfg["input"]["context"], cfg["input"]["stride"], cfg["input"]["logical_windows"]):
        raise ValueError("The P1 fixture departure would alter the original legal token shapes")
    return registration, trial


def load_models(project, cfg, registration, generic):
    source = cfg["model"]
    directory = project / source["canonical_directory"]
    acquisition = checked(directory.parent / "acquisition.json", source["acquisition_sha256"])
    if (acquisition["model_id"], acquisition["revision"]) != (source["id"], source["revision"]):
        raise ValueError("Pretrained teacher manifest identifies a different source revision")
    for filename, check in (("model.safetensors", "weights_sha256"), ("config.json", "config_sha256"),
                            ("tokenizer.json", "tokenizer_sha256")):
        p = directory / filename
        if sha256(p) != source[check] or acquisition["files"][filename]["sha256"] != source[check]:
            raise ValueError(f"Exact model or tokenizer file changed: {filename}")
    teacher = GPT2LMHeadModel.from_pretrained(directory, local_files_only=True, use_safetensors=True,
                                              torch_dtype=torch.float32, attn_implementation="sdpa",
                                              trust_remote_code=False)
    freeze_teacher(teacher)
    if (teacher.config.n_layer, teacher.config.n_embd, teacher.config.vocab_size) != (
            source["teacher_depth"], source["teacher_width"], source["vocabulary"]):
        raise ValueError("Wrong pinned public teacher architecture")
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    if tokenizer.get_vocab_size(with_added_tokens=True) != source["vocabulary"]:
        raise ValueError("Wrong vocabulary at the corrected source boundary")
    native = registration["native_training"]["language"]
    student_config = GPT2Config(vocab_size=source["vocabulary"], n_positions=native["positions"],
                                n_layer=source["student_depth"], n_embd=source["student_width"],
                                n_head=source["student_heads"], use_cache=False, bos_token_id=teacher.config.bos_token_id,
                                eos_token_id=teacher.config.eos_token_id, resid_pdrop=native["dropout"],
                                embd_pdrop=native["dropout"], attn_pdrop=native["dropout"])
    student_config._attn_implementation = "sdpa"
    student = initialized_student(registration["study_id"], cfg["input"]["base_paired_seed"], student_config, CPU)
    init_sha = model_digest(student)
    if init_sha != cfg["input"]["expected_students_init_sha256"]:
        raise ValueError("Fixture changed the actual BASE initial student identity")
    random_seed = seed_for(cfg["packet"], cfg["diagnostic"]["random_teacher_seed_namespace"],
                           generic["controls"]["fixed_random_teacher"]["seed_stream"])
    random_config = GPT2Config.from_dict(teacher.config.to_dict())
    random_config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(random_seed)
        random_teacher = GPT2LMHeadModel(random_config)
    freeze_teacher(random_teacher)
    def identity(model):
        return {"tensor_sha256": model_digest(model), "depth": model.config.n_layer, "width": model.config.n_embd,
                "head_count": model.config.n_head, "parameters": sum(p.numel() for p in model.parameters())}
    a, b = identity(teacher), identity(random_teacher)
    if a["tensor_sha256"] == b["tensor_sha256"] or any(a[k] != b[k] for k in ("depth", "width", "head_count", "parameters")):
        raise ValueError("Random control teacher failed the same-architecture independent-initialization check")
    return student, teacher, random_teacher, tokenizer, {"genuine": a, "random": {**b, "seed": random_seed},
                                                        "student": identity(student)}


def actual_inputs(project, cfg, registration, tokenizer):
    setup = cfg["input"]
    ledger = project / setup["canonical_ledger"]
    if sha256(ledger / "language-manifest.json") != setup["ledger_sha256"]:
        raise ValueError("Corrected fit release manifest differs")
    tokens, _, manifest = load_lane(ledger, "train", tokenizer, vocab=cfg["model"]["vocabulary"])
    if manifest["payload_sha256"] != setup["fit_sha256"]:
        raise ValueError("Corrected fit source bytes differ")
    batches, audit = schedule_for(tokens, registration, setup["base_paired_seed"])
    if audit["schedule_sha256"] != setup["paired_tape_sha256"]:
        raise ValueError("Fixture data order or owned window tape differs from actual BASE")
    selected = batches[setup["fixture_step"]]
    if len(selected) != setup["logical_windows"] or max(len(w.ids) for w in selected) != setup["context"]:
        raise ValueError("Wrong actual logical batch shape")
    return tokens, selected, audit["scheduled_windows"][setup["fixture_step"]], manifest


def typed_tape(student_hidden, teacher_hidden, window, cfg):
    sb, tb, keys = _banks(student_hidden, teacher_hidden, window)
    case = cfg["diagnostic"]
    if len(keys) != case["item_count"]:
        raise ValueError("Fixture requires the registered complete four-item relation bank")
    permitted = set(range(window.first_target - 1, window.end - 1))
    indices = _eligible_positions(window)
    expected = [features.TokenKey(f"{window.epoch}/{window.document_id}/{window.start}-{window.end}",
                                 window.document_id, window.start+p, window.ids[p]) for p in indices]
    if expected != keys or any(window.start + p not in permitted for p in indices):
        raise ValueError("Relation endpoint includes a masked or misindexed causal predictor")
    tape = PairTape(tuple(keys), tuple(tuple(edge) for edge in case["paired_occurrences"]))
    if tape.keys != tuple(tb.keys) or tape.keys != tuple(sb.keys):
        raise ValueError("Paired native token feature banks differ in semantic keys")
    return sb, tb, tape, indices


@torch.no_grad()
def fit_bank(teacher, tokens, fixture, registration, cfg, generic):
    case = cfg["diagnostic"]
    exclude = {window.document_id for window in fixture}
    plan, _ = schedule_for({doc: ids for doc, ids in tokens.items() if doc not in exclude},
                           registration, case["bank_seed"])
    eligible = [batch[0] for batch in plan[:case["bank_candidate_updates"]]
                if len(_eligible_positions(batch[0])) == case["item_count"]]
    bank_windows = eligible[:case["bank_first_rows_needed"]]
    if len(bank_windows) != case["bank_first_rows_needed"]:
        raise ValueError("Registered fit-only covariance bank does not contain enough legal rows")
    start, cpu = time.perf_counter(), time.process_time()
    bank, actual, rows = [], [], []
    for window in bank_windows:
        ids, attn, _ = collate((window,), teacher.config.eos_token_id, CPU)
        hidden = _hidden(teacher, ids, attn)
        _, tb, tape, _ = typed_tape(hidden, hidden, window, cfg)
        canonical, gap = canonical_teacher_vector(tb, tape, case["kernel"])
        bank.append(canonical)
        actual.append(canonical[list(tape.project())])
        rows.append({"document_id": window.document_id, "window": [window.start, window.end, window.first_target],
                     "keys": [asdict(key) for key in tape.keys], "index": tape.indices, "diagonal_error_before_fix": gap})
    canonical, drawn = torch.stack(bank), torch.stack(actual)
    fit = fit_targets(canonical, drawn, items=case["item_count"],
                      eigen_floor=generic["controls"]["matched_gaussian"]["covariance_eigen_zero_floor_fp64"])
    receipt = {"excluded_fixture_documents": sorted(exclude), "rows": rows, "ordered_sha256": digest(rows),
               "teacher_forwards": len(rows), "native_context_tokens_processed": sum(len(w.ids) for w in bank_windows),
               "canonical_pairs": canonical.numel(), "ordered_occurrences": drawn.numel(),
               "collapsed": fit.collapsed, "mean_fp64": fit.mean.tolist(), "covariance_fp64": fit.covariance.tolist(),
               "factor_fp64": fit.factor.tolist(), "eigenvalues_fp64": fit.eigenvalues.tolist(),
               "true_canonical_vectors_fp64": canonical.tolist(), "ordered_values_fp64": drawn.tolist(),
               "active_wall_s": time.perf_counter()-start, "active_cpu_s": time.process_time()-cpu}
    return fit, receipt


def common_signals(student, teacher, tokens, windows, trial, cfg):
    pad = teacher.config.eos_token_id
    ce = torch.zeros((), dtype=torch.float32)
    kd = ce.clone()
    owners, mask_receipts, sampled_logit_checks = [], [], None
    reference_ce, reference_kd = 0.0, 0.0
    start, cpu = time.perf_counter(), time.process_time()
    for index, w in enumerate(windows):
        ids, attn, scored = collate((w,), pad, CPU)
        expected_positions = list(range(w.first_target-w.start-1, w.end-w.start-1))
        marks = scored[0].nonzero().flatten().tolist()
        correct = ids[:, 1:][scored]
        independently_shifted = list(tokens[w.document_id][w.first_target:w.end])
        if (marks != expected_positions or correct.tolist() != independently_shifted
                or ids[0].tolist() != list(w.ids) or not attn.all()):
            raise ValueError("Fixture mask differs from independently owned next-token targets")
        owners.extend((w.document_id, k) for k in range(w.first_target, w.end))
        with torch.no_grad():
            ht = _hidden(teacher, ids, attn)
            fixed = teacher.lm_head(ht[:, :-1][scored])
        with (nullcontext() if index == 0 else torch.no_grad()):
            emb = student.transformer.wte(ids).detach().requires_grad_(index == 0)
            hs = student.transformer(inputs_embeds=emb, attention_mask=attn, use_cache=False,
                                     return_dict=True).last_hidden_state
            logits = student.lm_head(hs[:, :-1][scored])
            row_ce = baselines.task_cross_entropy(logits, correct) * len(correct)
            row_kd = baselines.output_kd(logits, fixed, temperature=trial.temperature) * len(correct)
        ce, kd = ce + row_ce, kd + row_kd
        with torch.no_grad():
            ps = torch.log_softmax(logits.detach().double(), dim=-1)
            reference_ce -= ps.gather(1, correct[:, None]).sum().item()
            soft_s = torch.log_softmax(logits.detach().double() / trial.temperature, dim=-1)
            soft_t = torch.log_softmax(fixed.double() / trial.temperature, dim=-1)
            reference_kd += (soft_t.exp() * (soft_t-soft_s)).sum().item() * trial.temperature**2
            if index == 0:
                count = min(8, len(correct))
                own_positions = torch.tensor(marks[:count], dtype=torch.long)
                expected_student = student(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True).logits[0]
                expected_teacher = teacher(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True).logits[0]
                sampled_logit_checks = {"predictor_offsets_in_first_window": marks[:count],
                    "full_vocab_columns": logits.shape[-1],
                    "max_abs_student_vs_public_logits": (logits[:count]-expected_student[own_positions]).abs().max().item(),
                    "max_abs_teacher_vs_public_logits": (fixed[:count]-expected_teacher[own_positions]).abs().max().item()}
        if index == 0:
            states = emb, hs, ht, ids, attn, fixed[:min(8, len(correct))]
        mask_receipts.append({"doc": w.document_id, "window": [w.start, w.end, w.first_target],
                              "owned_offsets_count": len(marks), "predictor_positions_sha256": digest(marks)})
    n = len(owners)
    if n != cfg["input"]["expected_owned_tokens"] or n != len(set(owners)):
        raise ValueError("Owned targets overlap or differ from actual Stage1 logical batch")
    ce, kd = ce/n, kd/n
    diagnostics = {**sampled_logit_checks, "task_mean": ce.item(), "true_kd_mean": kd.item(), "owned_targets": n,
                   "independent_fp64_task_mean": reference_ce/n, "independent_fp64_kd_mean": reference_kd/n,
                   "max_abs_independent_ce_kd_difference": max(abs(ce.item()-reference_ce/n),
                                                             abs(kd.item()-reference_kd/n)),
                   "owner_keys_sha256": digest(owners), "windows": mask_receipts,
                   "active_wall_s": time.perf_counter()-start, "active_cpu_s": time.process_time()-cpu}
    bounds = cfg["thresholds"]
    if (max(diagnostics["max_abs_student_vs_public_logits"], diagnostics["max_abs_teacher_vs_public_logits"])
            > bounds["public_sampled_fp32_logit_abs"]
            or diagnostics["max_abs_independent_ce_kd_difference"] > bounds["independent_fp64_mean_ce_kd_abs"]):
        raise ArithmeticError("Exact vocabulary or genuine output-KD parity fell outside preregistered bounds")
    return ce, kd, states, diagnostics


def run_controls(student, teacher, random_teacher, registration, selected, fit, common, states, trial, cfg, generic):
    ce, kd = common
    e, hs, ht, ids, attn, fixed = states
    upper = cfg["thresholds"]
    g_ce = torch.autograd.grad(ce, e, retain_graph=True)[0]
    g_kd = torch.autograd.grad(kd, e, retain_graph=True)[0]
    g_common = (1-trial.beta)*g_ce + trial.beta*g_kd
    if min(g_ce.norm().item(), g_kd.norm().item()) <= upper["common_gradient_min_l2"]:
        raise ArithmeticError("The actual common task or genuine-teacher KD embedding path is detached")
    first = selected[0]
    sb, tb, tape, relative = typed_tape(hs, ht, first, cfg)
    random_start = time.perf_counter()
    with torch.no_grad():
        random_h = _hidden(random_teacher, ids, attn)
        _, random_bank, _, _ = typed_tape(hs.detach(), random_h, first, cfg)
        marked = list(range(first.first_target-first.start-1, first.end-first.start-1))[:len(fixed)]
        shuffled_logits = random_teacher.lm_head(random_h[0, marked])
        wrong_kd_logit_distance = (shuffled_logits - fixed).abs().mean().item()
    if wrong_kd_logit_distance <= upper["forced_wrong_teacher_logit_min_mean_abs"]:
        raise ValueError("Random teacher substitution is uninformative at the chosen genuine KD logit sample")
    random_forward_and_probe_wall = time.perf_counter() - random_start
    diag = cfg["diagnostic"]
    options = diag["kernel"]
    original, manifest = _semantic_terms(hs, ht, first, trial, registration["native_training"]["language"],
                                          registration["losses"], {})
    original_vjp = torch.autograd.grad(original["relation"], e, retain_graph=True)[0]
    pair_index = list(tape.project())
    effective_covariance = (fit.factor @ fit.factor.T)[pair_index][:, pair_index]
    if (pair_index[0] != pair_index[2] or not torch.equal(effective_covariance[0], effective_covariance[2])
            or not torch.equal(effective_covariance[:, 0], effective_covariance[:, 2])):
        raise ValueError("Repeated typed edge fails exact shared occurrence covariance projection")
    s_values = student_relation_values(sb, tape, options).values
    common_id = digest([ce.item(), kd.item(), g_ce.tolist(), g_kd.tolist()])
    output = []
    for name in CONTROL_NAMES:
        start, process = time.perf_counter(), time.process_time()
        relationship = target_for(name, tape, tb, random_bank if name == "fixed_random_teacher" else tb,
                                   fit, generic, seed=trial.seed, step=cfg["input"]["fixture_step"],
                                   kernel_settings=options)
        target_cost = time.perf_counter()-start
        target_cpu = time.process_time()-process
        if relationship.values[0] != relationship.values[2]:
            raise ValueError("Repeated legal edge received two target values")
        raw = baselines.relation_loss(s_values, relationship.values, delta=registration["losses"]["huber_delta"])
        weights = {"task": 1-trial.beta, "output_kd": trial.beta, "relation": trial.relation_coefficient}
        total = baselines.combine_losses({"task": ce, "output_kd": kd, "relation": raw}, weights)
        tg, eg = torch.autograd.grad(raw, (sb.values, e), retain_graph=True)
        net = torch.autograd.grad(total, e, retain_graph=True)[0]
        g_diff = (net - (g_common + trial.relation_coefficient*eg)).abs().max().item()
        if (g_diff > upper["combined_grad_max_abs"] or not torch.isfinite(net).all()
                or min(tg.norm().item(), eg.norm().item()) <= upper["common_gradient_min_l2"]):
            raise ArithmeticError(f"Inactive feature/input derivative or altered common KD gradient for {name}")
        extra = {}
        if name in {"true_teacher", "permuted_item", "fixed_random_teacher"}:
            selected_teacher = random_bank if name == "fixed_random_teacher" else tb
            manual = independent_r1(selected_teacher.values, relationship.source_order_indices, qubits=4, scale=trial.scale)
            e_vals = (relationship.values.double()-manual).abs().max().item()
            if e_vals > upper["independent_fp64_relation_target_abs"]:
                raise ArithmeticError("Detached target is inconsistent with independent FP64 R1")
            extra["manual_target_max_abs"] = e_vals
        if name == "true_teacher":
            discrepancy = max(abs(raw.item()-original["relation"].item()), (eg-original_vjp).abs().max().item())
            if discrepancy > upper["selected_relation_abs"]:
                raise ArithmeticError("Matched original language relation or its live input path changed")
            extra["original_relation_and_embedding_max_abs_error"] = discrepancy
        output.append({"method": name, "common_signal_sha256": common_id, "objective": total.item(),
                       "target": relationship.values.tolist(), "target_population_variance": (
                           relationship.values.double().var(unbiased=False).item()),
                       "relation": raw.item(), "feature_gradient_l2": tg.norm().item(),
                       "embedding_gradient_l2": eg.norm().item(), "combined_gradient_max_abs_discrepancy": g_diff,
                       "target_source_indices": relationship.source_order_indices, "target_construction_wall_s": target_cost,
                       "target_construction_cpu_s": target_cpu, "method_metadata": relationship.metadata, **extra})
    return {"cases": output, "tape": manifest, "absolute_relation_predictor_positions": [first.start+p for p in relative],
            "repeat_covariance_ordinals": pair_index, "ordered_target_covariance": effective_covariance.tolist(),
            "mean_abs_random_vs_genuine_logit_difference": wrong_kd_logit_distance, "first_embedding_CE_vjp_l2": g_ce.norm().item(),
            "first_embedding_true_KD_vjp_l2": g_kd.norm().item(),
            "random_first_row_teacher_wall_s_including_lm_check": random_forward_and_probe_wall}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh raw artifact directory")
    cfg_file = ROOT / "configs/experiments/ctrl001_language_fixture.json"
    cfg = read_json(cfg_file)
    generic = {**read_json(ROOT / "configs/experiments/ctrl001_prep.json"), "packet": cfg["packet"]}
    runtime = bind_cpu(cfg["runtime"]["cpu_logical"])
    runtime.update({"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "argv": sys.argv, "python": sys.executable,
                    "source_sha256": {p.name: sha256(p) for p in HERE.glob("*.py")}})
    start, cpu = time.perf_counter(), time.process_time()
    registration, trial = bound_recipe(args.project_root, cfg, generic)
    s, t, random_t, tokenizer, identities = load_models(args.project_root, cfg, registration, generic)
    tokens, windows, tape, source = actual_inputs(args.project_root, cfg, registration, tokenizer)
    fit, bank = fit_bank(t, tokens, windows, registration, cfg, generic)
    bank["draw_probe"] = covariance_probe(fit, bank, generic)
    ce, kd, states, common = common_signals(s, t, tokens, windows, trial, cfg)
    results = run_controls(s, t, random_t, registration, windows, fit, (ce, kd), states, trial, cfg, generic)
    for label, model in (("genuine", t), ("random", random_t)):
        if any(p.requires_grad or p.grad is not None for p in model.parameters()) or (
                model_digest(model) != identities[label]["tensor_sha256"]):
            raise RuntimeError("Frozen teacher tensors or derivative ownership changed")
    if model_digest(s) != identities["student"]["tensor_sha256"]:
        raise ValueError("The diagnostic changed an original student weight")
    active = time.perf_counter()-start
    if active > cfg["runtime"]["max_elapsed_seconds"]:
        raise RuntimeError("Excess CPU fixture budget")
    args.output.mkdir(parents=True)
    write_json(args.output / "fit-bank.json", bank)
    write_json(args.output / "readout.json", {"common": common, "controls": results, "original_tape_windows": tape})
    receipt = {"scope": cfg["scope"], "runtime": runtime, "config_sha256": sha256(cfg_file), "source": source,
               "models": identities, "diagnostic_anchor": asdict(trial), "wikitext_c01_selection": None,
               "optimizer_updates": 0, "full_parameter_trajectory_updates": 0,
               "development_payload_opened": False, "protected_access": False,
               "fit_bank_sha256": sha256(args.output / "fit-bank.json"),
               "readout_sha256": sha256(args.output / "readout.json"), "active_wall_s": active,
               "active_cpu_s": time.process_time()-cpu}
    write_json(args.output / "receipt.json", receipt)
    print(json.dumps({"owned": common["owned_targets"], "target_branches": len(results["cases"]),
                      "receipt_sha256": sha256(args.output / "receipt.json")}, sort_keys=True))


if __name__ == "__main__":
    main()
