"""Read a released fitting-only evidence directory or ZIP. No model or optimizer is constructed."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
from statistics import median
import subprocess
from zipfile import ZipFile

from census import census

STATES = ("cold", "ordinary_kd", "row_l2_sparse_r1")
ALL = "all_unique_parameters"
HERE = Path(__file__).resolve().parent
BASE_PROBE = "W2-SMALL-R1-P8-GRAD"
EDGES = [[0, 1], [1, 2], [0, 1], [2, 3]]
GRAD = "gradient_grams"
ADAM = "fp32_rounded_counterfactual_adamw_displacement_grams"


def require(value, message):
    if not value:
        raise ValueError(message)


def close(actual, expected, label, scale=0):
    require(math.isfinite(actual) and math.isfinite(expected), f"Nonfinite {label}")
    tolerance = 5e-12 * max(abs(actual), abs(expected), scale, 1e-280)
    require(abs(actual - expected) <= tolerance, f"{label}: {actual} vs {expected}")


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return digest(json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                             allow_nan=False).encode())


def blob(ref):
    return subprocess.check_output(["git", "show", ref])


def named_shapes():
    h = 384
    modules = {"transformer.wte": (50257*h,), "transformer.wpe": (1024*h,),
               "transformer.ln_f": (h,h)}
    for i in range(6):
        prefix = f"transformer.h.{i}."
        for suffix, sizes in {
            "ln_1": (h, h), "attn.c_attn": (h*3*h, 3*h), "attn.c_proj": (h*h, h),
            "ln_2": (h, h), "mlp.c_fc": (h*4*h, 4*h), "mlp.c_proj": (4*h*h, h),
        }.items():
            modules[prefix+suffix] = sizes
    return {f"{name}.{component}": size for name, sizes in modules.items()
            for component, size in zip(("weight", "bias"), sizes)}


def nested_groups():
    shapes = named_shapes()
    leaves = {}
    for name, size in shapes.items():
        group = name.rsplit(".", 1)[0]
        leaves[group] = leaves.get(group, 0) + size
    groups = {f"transformer.h.{i}": [k for k in leaves if k.startswith(f"transformer.h.{i}.")] for i in range(6)}
    groups[ALL] = list(leaves)
    return leaves, groups


def check_grams(table, auxiliary):
    leaves, groups = nested_groups()
    require(set(table) == set(leaves) | set(groups), "Incorrect block or leaf membership")
    shape = {**leaves, **{k:sum(leaves[c] for c in members) for k,members in groups.items()}}
    norms = ["ordinary_l2", "combined_l2", "combined_minus_ordinary_l2"]
    if auxiliary:
        norms += ["weighted_relation_l2", "direct_minus_composed_l2", "f64_composed_gradient_l2"]
    for name, r in table.items():
        require(r["parameters"] == shape[name] and all(r[k] >= 0 and math.isfinite(r[k]) for k in norms),
                f"Norm or dimension in {name}")
        a,b,d = (r[k] for k in norms[:3])
        if a:
            close(r["combined_relative_change"], d/a, "relative total change")
        else:
            require(r["combined_relative_change"] is None, "undefined relative total")
        if a and b:
            cos = r["ordinary_combined_cosine"]
            require(-1 <= cos <= 1, "combined cosine")
            close(d*d, a*a + b*b - 2*a*b*cos, "combined law of cosines", (a+b)**2)
        else:
            require(r["ordinary_combined_cosine"] is None, "undefined cosine")
        if auxiliary:
            c,e = r["weighted_relation_l2"],r["direct_minus_composed_l2"]
            if a:
                close(r["weighted_relation_to_ordinary"], c/a, "aux/base")
            if a and c:
                cos = r["ordinary_relation_cosine"]
                require(-1 <= cos <= 1, "auxiliary cosine")
                close(r["f64_composed_gradient_l2"]**2, a*a+2*a*c*cos+c*c, "weighted Gram norm", (a+c)**2)
            else:
                require(r["ordinary_relation_cosine"] is None, "undefined auxiliary cosine")
            require(abs(d-c) <= e + 1e-11*max(c,d,e,1e-280) and e<=d+c+1e-11*max(c,d,e,1e-280),
                    "triangle bound for direct-minus-composed residual")
            for k in ("combined_equals_ordinary_on_relation_coords", "f32_composed_equals_ordinary_on_relation_coords"):
                require(0 <= r[k] <= r["nonzero_relation_coords"] <= r["parameters"], "coordinate count")
    for key, children in groups.items():
        for n in norms:
            close(table[key][n]**2, math.fsum(table[sub][n]**2 for sub in children), f"{key}.{n}")
        for n, other in [("ordinary_combined_cosine","combined_l2")] + (
                [("ordinary_relation_cosine","weighted_relation_l2")] if auxiliary else []):
            def cross(r):
                return r["ordinary_l2"] * r[other] * (r[n] or 0)
            close(cross(table[key]), math.fsum(cross(table[sub]) for sub in children), n,
                  table[key]["ordinary_l2"]*table[key][other])
        if auxiliary:
            for k in ("nonzero_relation_coords", "combined_equals_ordinary_on_relation_coords",
                      "f32_composed_equals_ordinary_on_relation_coords"):
                require(table[key][k] == sum(table[sub][k] for sub in children), "coordinate partitions")


def rng_and_state(state, pop, arm):
    require(set(state["named_parameter_names"]) == set(named_shapes()) and
            len(state["named_parameter_names"]) == state["unique_tensors"] == 76 and
            state["unique_parameters"] == sum(named_shapes().values()) == 30339456, "Named native census")
    require(state["tied_alias"] == ["transformer.wte.weight","lm_head.weight"] and state["no_gradient_clipping"],
            "Tied embedding or gradient clipping")
    group = state["param_group"]
    require((group["lr"], group["weight_decay"], group["betas"], group["eps"]) ==
            (.00005, .01, [.9,.999], 1e-8) and group["decoupled_weight_decay"] and
            not any(group[k] for k in ("amsgrad","maximize","differentiable","capturable","foreach","fused")),
            "AdamW configuration")
    cold = arm == "cold"
    require((state["completed_adam_updates"],state["counterfactual_adam_step"]) ==
            ((0,1) if cold else (127,128)), "Counterfactual cursor")
    if cold:
        require(state["state_sha256"] == pop["cold_sha256"] and state["checkpoint_sha256"] is None and
                state["rng_sha256"]["cpu"] == pop["cold_cpu_rng_sha256"], "Cold source")
    else:
        require(state["checkpoint_sha256"] == pop["final_checkpoints"][arm]["sha256"], "Warm source")


def row_readout(row, witness, state):
    a,b = row["native_ordinary"],row["native_combined"]
    require(row["witness"] == witness and a["valid_targets"] == b["valid_targets"] == witness["owned_targets"]
            and all(a[k] == b[k] for k in ("task_ce_sum","kd_sum")) and a["relation"] is None, "Unpaired ordinary objective")
    graph = {k:b["relation"][k] for k in ("keys","pairs","triples")}
    require(graph["pairs"] == EDGES and canonical(graph)==witness["relation_sha256"], "First-B1 keyed graph")
    require(row["paired_rng_before"] == state["rng_sha256"] and row["applied_updates"]==0, "Read-only RNG")
    for key in ("ordinary_amp","combined_amp"):
        amp=row[key]
        flags=amp["found_inf_per_device"]
        require(amp["actual_optimizer_step_calls"]==0 and amp["native_scale_before"]==state["amp"] and
                bool(flags) and all(math.isfinite(v) and v>=0 for v in flags.values()), "Scale or live update")
        for part in ["scaled","unscaled"]:
            f=amp[part]
            require(f["tensors_with_grad"]==76 and f["finite"]==(f["finite_tensors"]==76)==amp["would_apply"]
                    and amp["would_apply"]==(not any(flags.values())), "Ordinary/combined AMP event")
    rel=row["isolated_weighted_relation_amp_finite"]
    names=rel["disconnected_parameters"]
    require(len(set(names))==len(names) and set(names)<=set(named_shapes()) and len(names)+rel["tensors_with_grad"]==76
            and rel["finite"]==(rel["finite_tensors"]==rel["tensors_with_grad"]), "Isolated connected set")
    defined=row["ordinary_amp"]["would_apply"] and row["combined_amp"]["would_apply"]
    require((row[GRAD] is not None)==defined,"Undefined gradient misrepresented")
    if defined:
        check_grams(row[GRAD],rel["finite"])
    check_grams(row[ADAM],False)
    grad=(row[GRAD] or {}).get(ALL,{})
    adam=row[ADAM][ALL]
    base=grad.get("ordinary_l2")
    out={k:grad.get(k) for k in ("ordinary_l2","weighted_relation_l2","weighted_relation_to_ordinary",
                                 "ordinary_relation_cosine","combined_relative_change","ordinary_combined_cosine",
                                 "nonzero_relation_coords","combined_equals_ordinary_on_relation_coords",
                                 "f32_composed_equals_ordinary_on_relation_coords")}
    out.update(direct_minus_composed_over_base=grad["direct_minus_composed_l2"]/base if base and rel["finite"] else None,
               adam_relative_displacement=adam["combined_relative_change"],adam_cosine=adam["ordinary_combined_cosine"],
               adam_base_displacement=adam["ordinary_l2"],adam_difference_l2=adam["combined_minus_ordinary_l2"],
               ordinary_would_apply=row["ordinary_amp"]["would_apply"],combined_would_apply=row["combined_amp"]["would_apply"],
               disconnected=names,isolated_finite=rel["finite"])
    return out


class Records:
    def __init__(self, source):
        self.source = source
        self.archive = None
        if not Path(source).is_dir():
            raw = Path(source).read_bytes() if Path(source).is_file() else blob(source)
            self.archive = ZipFile(BytesIO(raw))

    def raw(self, filename):
        if self.archive:
            found = [k for k in self.archive.namelist() if PurePosixPath(k).name == filename]
            require(len(found)==1, f"Ambiguous or absent native record {filename}")
            return self.archive.read(found[0])
        return (Path(self.source)/filename).read_bytes()

    def get(self, name):
        return json.loads(self.raw(name))


def validate(source):
    records = Records(source)
    original = census()
    signature=json.loads((HERE/"SOURCE-REVIEW.json").read_bytes())
    gate=records.get("gate.json")
    term=records.get("terminal.json")
    identity=records.get("identity.json")
    meter=[json.loads(k) for k in records.raw("meter.jsonl").splitlines()]
    require(term["source_sha256"]==gate["source_sha256"]==identity["source_sha256"]==signature["source_sha256"] and
            term["gate_sha256"]==identity["gate_sha256"]==digest(records.raw("gate.json")) and
            gate["independent_review_sha256"]==digest((HERE/"SOURCE-REVIEW.json").read_bytes()), "Source or grant")
    require(gate["registration_sha256"]==signature["registration_sha256"] and
            identity["fit_tape_sha256"]==original["fixed_tape"] and identity["inputs"]["development_data_payload_opened"] is False,
            "Identity/inputs")
    require(term["execution_id"]==BASE_PROBE and term["status"]=="complete" and term["error"] is None and
            (term["paired_probes"],term["paired_owner_presentations"],term["physical_fit_target_presentations_precharged"],
             term["ordered_auxiliary_occurrences_precharged"],term["applied_updates"],term["development_evaluations"],
             term["development_scores_read"])==(24,6522,13044,96,0,0,0), "Terminal dose")
    require([m["event"] for m in meter]==["measure_begin"]+
            ["paired_backprop_precharge","paired_backprop_complete"]*24+["terminal"] and
            meter[0]["pid"]==term["pid"] and meter[-1]["status"]==term["status"],"Missing journal event")
    cells=[]
    state_summaries=[]
    field_hashes={}
    for pop in original["population"]:
        seed=pop["master_seed"]
        for arm in STATES:
            state=records.get(f"state-{seed}-{arm}.json")
            rng_and_state(state,pop,arm)
            start=len(cells)
            for witness in original["one_based_batches"]:
                i=len(cells)
                step=witness["step"]
                filename=f"probe-{seed}-{arm}-{step:03}.json"
                raw=records.raw(filename)
                row=json.loads(raw)
                pre,post=meter[2*i+1:2*i+3]
                require((row["seed"],row["state"],row["step_one_based"])==(seed,arm,step) and
                        (pre["seed"],pre["state"],pre["step_one_based"])==(seed,arm,step) and
                        pre["index"]==post["index"]==i+1 and pre["owned_targets_per_route"]==witness["owned_targets"]
                        and pre["physical_full_batch_presentations"]==2 and pre["applied_updates"]==post["applied_updates"]==0
                        and digest(raw)==post["sha256"],"Reordered/modified field")
                field_hashes[filename]=digest(raw)
                metrics=row_readout(row,witness,state)
                cells.append(dict(seed=seed,state=arm,step=step,**metrics,curve_s=row["curve_seconds"],
                                  peak_allocated=row["peak_allocated_bytes"],peak_reserved=row["peak_reserved_bytes"]))
            subset=cells[start:]
            def describe(k):
                values=[r[k] for r in subset if r[k] is not None]
                return dict(n=len(values),median=median(values),range=[min(values),max(values)]) if values else dict(n=0)
            names=("weighted_relation_to_ordinary","ordinary_relation_cosine","combined_relative_change",
                   "direct_minus_composed_over_base","adam_relative_displacement","adam_cosine")
            state_summaries.append(dict(seed=seed,state=arm,**{k:describe(k) for k in names}))
            returned=records.get(f"summary-{seed}-{arm}.json")
            require(returned["seed"]==seed and returned["state"]==arm and
                    returned["anchors"]==[w["step"] for w in original["one_based_batches"]], "Summary membership")
            for source,key,output in [(GRAD,"weighted_relation_to_ordinary","weighted_relation_to_ordinary"),
                                      (GRAD,"ordinary_relation_cosine","ordinary_relation_cosine"),
                                      (GRAD,"combined_relative_change","combined_relative_change"),
                                      (ADAM,"combined_relative_change","adam_relative_displacement"),
                                      (ADAM,"ordinary_combined_cosine","adam_cosine")]:
                published=returned["full_parameter_four_anchor_statistics"][f"{source}/{key}"]
                rebuilt=state_summaries[-1][output]
                require(rebuilt["n"]==published["defined_anchors"]==4-published["undefined_anchors"], "Summary counts")
                require(published["median"]==rebuilt.get("median") and published["range"]==rebuilt.get("range"),
                        "Summary mismatch")
    return dict(execution_id=BASE_PROBE,status=term["status"],native_pid=term["pid"],gate_sha256=term["gate_sha256"],
                terminal_sha256=digest(records.raw("terminal.json")),runtime=identity["runtime"],
                native_seconds=term["duration_native_s"],synchronized_curves_s=math.fsum(r["curve_s"] for r in cells),
                maximum_allocated_bytes=max(r["peak_allocated"] for r in cells),
                maximum_reserved_bytes=max(r["peak_reserved"] for r in cells),source_sha256=signature["source_sha256"],
                field_hashes=field_hashes,cells=cells,state_summaries=state_summaries,
                fitting_presentations=13044,paired_owned=6522,edge_occurrences=96,optimizer_steps=0,development_evaluations=0)


def physical(field, reference):
    record=Path(reference)
    raw=record.read_bytes() if record.is_file() else blob(reference)
    obs=json.loads(raw)
    wall=obs["elapsed_process_s"]
    cap=obs.get("wall_cap_s",obs.get("hard_cap_s"))
    active=obs.get("active_at_exit",obs.get("job_active_processes_at_exit"))
    require(obs["gate_sha256"]==field["gate_sha256"] and obs["native_pid"]==field["native_pid"]
            and obs["exit_code"]==0 and active==0 and obs["hard_timeout"] is False, "Independent process closure/PID")
    require(0 < field["synchronized_curves_s"] <= field["native_seconds"] <= wall <= 180
            and (cap is None or cap==180), "Independent physical elapsed bounds")
    require(not obs.get("synthetic",False), "Synthetic process receipt")
    return dict(observer_sha256=digest(raw),physical_seconds=wall,cap_s=180,exit_code=0,
                native_pid=obs["native_pid"],outside_reported_synchronized_curves_s=wall-field["synchronized_curves_s"])


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("source",help="Native fitting-only output directory, ZIP or git-ref:path-to-ZIP")
    parser.add_argument("--observer", help="Independent OS observer as file or git-ref:path")
    args=parser.parse_args()
    report=validate(args.source)
    if args.observer:
        report["operating"]=physical(report,args.observer)
    print(json.dumps(report, indent=2,allow_nan=False))
