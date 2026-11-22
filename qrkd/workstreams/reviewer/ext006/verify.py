"""Independent checks of EXT-006 fit identities, targets, full-network updates and cost."""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

Q = "S02_dense_fidelity_4w_r2"
R = "rbf_mean_squared_difference_v1"
SRC = "d03febc79fe755f58daf8f3a613361587fb6051b"
CHECKPOINT = "a3fb51f5809cc3704ff43c3da25f734f4a72211fa5315f6d157667bb2e1099db"
files = {
    "train-images-idx3-ubyte": "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    "train-labels-idx1-ubyte": "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
}


def read(p):
    return json.loads(p.read_bytes())


def h(data):
    return sha256(data).hexdigest()


def canon(obj):
    return h(
        json.dumps(
            obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    )


def array_hash(x):
    return h(x.detach().contiguous().numpy().tobytes())


def close(x, y, atol=1e-10):
    assert abs(x - y) <= atol, (x, y)


def load(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def denied(fn):
    try:
        fn()
    except (KeyError, ValueError):
        return True
    raise AssertionError("invalid cache request accepted")


class Net(nn.Module):
    def __init__(self, arch):
        super().__init__()
        layers = []
        a = 1
        channels, dim = {"W": ((12, 16), 32), "N": ((4, 8), 8), "D": ((6,), 8)}[arch]
        for b in channels:
            layers.extend([nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
            a = b
        self.trunk = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(3))
        self.embedding = nn.Linear(9 * a, dim)
        self.readout = nn.Linear(dim, 10)

    def forward(self, x):
        z = torch.tanh(self.embedding(self.trunk(x).flatten(1)))
        return self.readout(z), z


def pairs():
    candidates = [(i, j) for i in range(32) for j in range(i + 1, 32)]
    return [random.Random(2991 + k).sample(candidates, 32) for k in range(8)]


def study(canonical, folder):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(canonical / "src"))
    from qrkd.cached_teacher_relation import TargetCache, TargetContext
    from qrkd.vision_models import build_vision_model
    from qrkd.training import model_digest

    for f in ("cached_teacher_relation.py", "vision_models.py", "training.py"):
        expected = subprocess.check_output(["git", "show", SRC + ":src/qrkd/" + f])
        assert (canonical / "src/qrkd" / f).read_bytes().replace(
            b"\r\n", b"\n"
        ) == expected
    spec = spec_from_file_location(
        "independent_statevector",
        Path(__file__).resolve().parents[1] / "ext005/verify.py",
    )
    old = module_from_spec(spec)
    spec.loader.exec_module(old)
    metrics = {}
    art = canonical / "artifacts"
    manifest = read(folder / "manifest.json")
    for path, v in manifest["files"].items():
        f = folder / path
        assert f.stat().st_size == v["bytes"] and h(f.read_bytes()) == v["sha256"]
    assert len(manifest["files"]) == 118
    raw = canonical / "data/vision/MNIST/raw"
    assert all(h((raw / f).read_bytes()) == v for f, v in files.items())
    images = np.memmap(
        raw / "train-images-idx3-ubyte",
        mode="r",
        dtype="u1",
        offset=16,
        shape=(60000, 28, 28),
    )
    labels = np.memmap(
        raw / "train-labels-idx1-ubyte", mode="r", dtype="u1", offset=8, shape=(60000,)
    )
    prior = read(art / "train-001-t1-mnist-fixed/dataset.json")
    bank = read(art / "BANK-001-B1-MNIST-20261122/manifest.json")
    bankgroups = {g for c in bank["cohorts"].values() for g in c["group_hashes"]}
    banned = (
        set(prior["train"])
        | set(prior["dev"])
        | {i for i in range(60000) if h(f"mnist/train/{i:05d}".encode()) in bankgroups}
    )
    assert len(banned) == 1728
    ranked = sorted(
        set(range(60000)) - banned,
        key=lambda i: sha256(f"qrkd-ext006-r1/{i}".encode()).digest(),
    )
    seen = {h(images[i].tobytes()) for i in banned}
    seen_ids = set()
    cursor = 0
    cap = read(folder / "capture.json")
    tfile = art / "train-001-t1-mnist-fixed/teacher.pt"
    assert h(tfile.read_bytes()) == CHECKPOINT
    teacher = build_vision_model("mnist", "teacher").eval().requires_grad_(False)
    teacher.load_state_dict(load(tfile)["state"])
    tid = model_digest(teacher)
    assert tid == cap["teacher"]["tensor_sha256"]
    data = {}
    targets = {}
    cacheobj = {}
    max_target = 0
    max_feature = 0
    for tag in ("A-fit", "A-eval", "B-fit", "B-eval"):
        m = cap["cells"][tag]
        d = load(folder / m["data_file"])
        data[tag] = d
        expected_count = 256 if tag.endswith("fit") else 384
        assert len(m["rows"]) == expected_count
        for j, row in enumerate(m["rows"]):
            while True:
                i = ranked[cursor]
                cursor += 1
                orig = images[i]
                trans = np.array(orig, copy=True)
                if tag[0] == "B":
                    trans[:, :2] = 0
                    trans[:, 2:] = orig[:, :-2]
                g = h(orig.tobytes())
                v = h(trans.tobytes())
                if g not in seen and v not in seen:
                    break
            assert (
                row["idx"] == i
                and row["original"] == g
                and row["view_sha256"] == v
                and i not in seen_ids
            )
            assert row["label"] == labels[i] == int(d["labels"][j]) and np.array_equal(
                d["images"][j, 0].numpy(), trans.astype("f4") / 255
            )
            seen.update((g, v))
            seen_ids.add(i)
        with torch.no_grad():
            outs = [teacher.forward_features(chunk) for chunk in d["images"].split(32)]
        logit = torch.cat([x for x, _ in outs])
        native = torch.cat([y for _, y in outs])
        feat = native.double().reshape(len(native), 32, 6).mean(2)
        err = float((feat - d["features"]).abs().max())
        max_feature = max(max_feature, err)
        assert torch.equal(logit, d["teacher"]) and err == 0
        if not tag.endswith("fit"):
            continue
        keys = [r["key"] for r in m["rows"]]
        source_keys = {s: i for i, s in enumerate(keys)}

        def fp(rows, values):
            return canon(
                [
                    files,
                    sorted(
                        (r["key"], r["original"], r["view_sha256"], array_hash(x))
                        for r, x in zip(rows, values)
                    ),
                ]
            )

        original = fp(m["rows"], native)
        assert original == fp(m["rows"][::-1], native.flip([0]))
        for kind, formula in ((Q, old.quantum), (R, old.rbf)):
            ref = m["caches"][kind]
            rec = read(folder / ref["file"])
            context = TargetContext(**rec["context"])
            assert (
                context.teacher_sha256 == tid
                and context.bank_sha256 == original
                and context.kernel == kind
                and len(rec["targets"]) == 256
            )
            cache = TargetCache.load(
                folder / ref["file"], sha256=ref["sha256"], context=context
            )
            ks = [(a, b) for a, b, z in rec["targets"]]
            p = torch.tensor(
                [(source_keys[a], source_keys[b]) for a, b in ks], dtype=torch.long
            )
            table = dict(zip(ks, formula(feat, p).tolist()))
            err = max(abs(table[a, b] - v) for a, b, v in rec["targets"])
            max_target = max(max_target, err)
            assert err < 1e-13
            requests = [(b, a) for a, b in reversed(ks[:3])] + [ks[0], ks[0]]
            ts = cache.lookup(requests, context=context, like=feat)
            assert (
                not ts.requires_grad
                and max(
                    abs(table[tuple(sorted(k))] - v)
                    for k, v in zip(requests, ts.tolist())
                )
                < 1e-13
            )
            targets[tag, kind] = {
                tuple(sorted((source_keys[a], source_keys[b]))): v
                for a, b, v in rec["targets"]
            }
            assert len(targets[tag, kind]) == 256 and set(targets[tag, kind]) == {
                (32 * k + i, 32 * k + j) for k, ps in enumerate(pairs()) for i, j in ps
            }
            if kind == Q:
                cacheobj[tag] = (cache, context)
                variants = [
                    replace(context, bank_sha256=fp(m["rows"], native.roll(1, 0))),
                    replace(context, teacher_sha256="0" * 64),
                    replace(context, cohort="eval"),
                    replace(context, view="another-view"),
                    replace(context, layer="next-layer"),
                    replace(context, preprocessing="wrong-adapter"),
                    replace(context, kernel=R),
                ]
                assert all(
                    denied(
                        lambda variant=variant: cache.lookup(
                            ks[:1], context=variant, like=feat
                        )
                    )
                    for variant in variants
                )
                assert denied(
                    lambda: cache.lookup(
                        [(keys[0], keys[40])], context=context, like=feat
                    )
                )
                assert denied(
                    lambda: TargetCache.load(
                        folder / ref["file"], sha256="0" * 64, context=context
                    )
                )
    assert len(seen_ids) == 1280
    ac, ax = cacheobj["A-fit"]
    bc, bx = cacheobj["B-fit"]
    assert denied(
        lambda: ac.lookup([next(iter(bc.entries))], context=bx, like=torch.empty(0))
    )
    metrics.update(
        source_groups=len(seen_ids),
        excluded_prior=len(banned),
        pixel_rows_inspected=cursor,
        max_target_error=max_target,
        max_regenerated_teacher_feature_error=max_feature,
        unique_targets_checked=1024,
        invalid_cache_requests=19,
    )
    # Quantify how exact regeneration changes the target on the same 32 pair positions.
    import copy

    changed_teacher = copy.deepcopy(teacher)
    with torch.no_grad():
        changed_teacher.trunk.conv3.weight.mul_(1.25)
    xs = data["A-fit"]["images"][:32]
    translated = torch.zeros_like(xs)
    translated[:, :, :, 2:] = xs[:, :, :, :-2]

    def teacher_features(net, x):
        with torch.no_grad():
            return net.forward_features(x)[1].double().reshape(len(x), 32, 6).mean(2)

    ps = torch.tensor(pairs()[0], dtype=torch.long)
    ordered_targets = torch.tensor(
        [targets["A-fit", Q][tuple(k)] for k in ps.tolist()], dtype=torch.float64
    )
    active_features = teacher_features(teacher, xs)
    regenerated = {}
    for name, z in (
        ("same_teacher_same_source", active_features),
        ("scale_teacher_conv3_1.25", teacher_features(changed_teacher, xs)),
        ("same_images_translated", teacher_features(teacher, translated)),
        ("change_feature_bin_order", active_features.roll(1, 1)),
        ("other_domain_ordinal_correspondence", data["B-fit"]["features"][:32]),
    ):
        diff = old.quantum(z, ps) - ordered_targets
        rmse = float(diff.square().mean().sqrt())
        regenerated[name] = rmse
        close(rmse, cap["checks"]["regenerated"][name]["rmse"], 1e-12)
    # A signed direction at a raw-image convolution independently checks that the relation reaches the early trunk.
    torch.manual_seed(917)
    model = Net("D").double()
    _, embed = model(xs.double())
    sim = old.rbf(embed, ps)
    rel = 0.5 * (sim - ordered_targets).square().mean()
    weight = model.trunk[0].weight
    grad = torch.autograd.grad(rel, weight)[0]
    norm = float(grad.norm())
    direction = grad / norm

    def shifted(alpha):
        alt = copy.deepcopy(model)
        with torch.no_grad():
            alt.trunk[0].weight.add_(alpha * direction)
            _, z = alt(xs.double())
            return float(0.5 * (old.rbf(z, ps) - ordered_targets).square().mean())

    slope = (shifted(1e-6) - shifted(-1e-6)) / 2e-6
    assert norm > 1e-9 and abs(slope - norm) < 1e-9
    metrics["regeneration_rmse"] = regenerated
    metrics["early_conv_grad"] = {"norm": norm, "fd": slope}
    # Independently train two of the tiny real CNNs from pixels and check every stored parameter block.
    nets = {}
    for domain, arch, seed in (("A", "N", 13007), ("B", "D", 13013)):
        torch.manual_seed(seed)
        net = Net(arch)
        opt = torch.optim.Adam(net.parameters(), lr=0.005)
        d = data[domain + "-fit"]
        init = {k: q.clone() for k, q in net.state_dict().items()}
        rng = random.Random(11391 + seed)
        table = targets[domain + "-fit", Q]
        steps = 0
        event = read(folder / "fits" / f"{domain}-{arch}-{seed}-cache.json")
        for epoch in range(4):
            blocks = list(range(8))
            rng.shuffle(blocks)
            for k in blocks:
                ids = list(range(k * 32, (k + 1) * 32))
                rng.shuffle(ids)
                reverse = {key: i for i, key in enumerate(ids)}
                globalp = [(i + k * 32, j + k * 32) for i, j in pairs()[k]]
                ordered = [
                    (j, i) if (pos + epoch) % 2 else (i, j)
                    for pos, (i, j) in enumerate(globalp)
                ]
                p = torch.tensor(
                    [(reverse[i], reverse[j]) for i, j in ordered], dtype=torch.long
                )
                logits, z = net(d["images"][ids])
                pred = torch.exp(-((z[p[:, 0]] - z[p[:, 1]]) ** 2).mean(-1))
                target = z.new_tensor([table[tuple(sorted(key))] for key in ordered])
                loss = (
                    F.cross_entropy(logits, d["labels"][ids])
                    + 2
                    * F.kl_div(
                        F.log_softmax(logits / 2, 1),
                        F.softmax(d["teacher"][ids] / 2, 1),
                        reduction="batchmean",
                    )
                    + 0.1 * F.smooth_l1_loss(pred, target)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                close(float(loss.detach()), event["trace"][steps]["loss"], 1e-6)
                steps += 1
        endpoint = load(folder / event["model_file"])
        delta = max(
            float((v - endpoint[k]).abs().max()) for k, v in net.state_dict().items()
        )
        block_changes = {
            k: float((initial - net.state_dict()[k]).abs().max())
            for k, initial in init.items()
        }
        assert all(x > 0 for x in block_changes.values()) and delta < 2e-6
        nets[domain + arch] = {
            "steps": steps,
            "end_max_error": delta,
            "min_parameter_tensor_change": min(block_changes.values()),
        }
    metrics["retrained"] = nets
    runs = [read(p) for p in (folder / "fits").glob("*.json")]
    assert len(runs) == 52
    study = [u for u in runs if not u["replay"]]
    assert len(study) == 51
    ix = {(u["domain"], u["arch"], u["seed"], u["arm"]): u for u in study}
    fits = 0
    n_predict = 0
    for u in runs:
        net = Net(u["arch"])
        net.load_state_dict(load(folder / u["model_file"]))
        net.eval()
        assert (
            sum(p.numel() for p in net.parameters()) == u["parameters"]
            and len(u["trace"]) == 32
        )
        for j in ("A", "B"):
            ev = data[j + "-eval"]
            with torch.no_grad():
                pred = torch.cat(
                    [net(chunk)[0] for chunk in ev["images"].split(64)]
                ).argmax(1)
            assert (
                pred.tolist() == u["final_eval"][j]["predictions"]
                and int((pred == ev["labels"]).sum()) == u["final_eval"][j]["hits"]
            )
            n_predict += 1
        if u["arm"] == "cache" and not u["replay"]:
            o = ix[u["domain"], u["arch"], u["seed"], "online"]
            assert (
                o["schedule_sha256"] == u["schedule_sha256"]
                and o["initial_sha256"] == u["initial_sha256"]
            )
            w2 = load(folder / o["model_file"])
            assert all(torch.equal(t, w2[k]) for k, t in net.state_dict().items())
            assert all(
                u["final_eval"][j]["predictions"] == o["final_eval"][j]["predictions"]
                for j in ("A", "B")
            )
            fits += 1
    repeat = next(u for u in runs if u["replay"])
    u = ix[repeat["domain"], repeat["arch"], repeat["seed"], repeat["arm"]]
    assert repeat["final_state_sha256"] == u["final_state_sha256"]
    metrics.update(
        paired_all_tensor_endpoints=fits, prediction_vectors_recomputed=n_predict
    )
    # Charge data setup, both extra evaluation views, serialization, and a single real cache reload.
    io = read(folder / "shared-reloads.json")
    reuse = read(folder / "reuse.json")
    life = read(folder / "lifecycle.json")
    cost = {}
    for dom in ("A", "B"):
        tag = dom + "-fit"
        c = cap["cells"][tag]["caches"][Q]
        cold = (
            c["context_s"]
            + c["generate_s"]
            + c["write_s"]
            + io[tag]["cache_reloads_s"][Q]
        )

        def setup(tag):
            cell = cap["cells"][tag]
            return (
                cell["capture_s"]
                + cell["adapter_s"]
                + cell["shared_tensor_write_s"]
                + io[tag]["tensor_file_and_checks_s"]
            )

        common = (
            cap["source_s"]
            + cap["weight_load_and_verify_s"]
            + setup(tag)
            + setup("A-eval")
            + setup("B-eval")
        )
        service = {}
        full = {}
        for arm in ("cache", "online"):
            rows = [r for r in study if r["domain"] == dom and r["arm"] == arm]
            service[arm] = median(
                math.fsum(t["target_s"] for t in r["trace"]) for r in rows
            )
            full[arm] = (
                common
                + int(arm == "cache") * cold
                + math.fsum(
                    sum(
                        r[k]
                        for k in (
                            "training_setup_s",
                            "training_loop_s",
                            "evaluation_s",
                            "serialization_s",
                        )
                    )
                    for r in rows
                )
            )
            close(
                full[arm],
                life["domains"][dom]["methods"][arm]["actual_sum_with_common_s"],
            )
        for n in (1, 3, 9, 30):
            f = reuse["frontiers"][dom]["forecast_totals"][str(n)]
            close(cold + n * service["cache"], f["teacher_service_cache_s"])
            close(n * service["online"], f["teacher_service_online_s"])
        cost[dom] = {
            "n": len(rows),
            "cache_hits": 1024 * len(rows),
            "cold": cold,
            "service": service,
            "lifecycle": full,
            "service_break_even": math.ceil(
                cold / (service["online"] - service["cache"])
            ),
        }
    metrics["cost"] = cost
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("canonical", type=Path)
    p.add_argument("raw", type=Path)
    a = p.parse_args()
    print(json.dumps(study(a.canonical, a.raw), indent=2))
