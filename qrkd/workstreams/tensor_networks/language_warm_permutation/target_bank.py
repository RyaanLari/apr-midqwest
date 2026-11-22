"""Derange intact detached fitting targets within the exact native pair layout."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import struct


WITNESS_SHA = "19bc3634447b228ada8a3068d0274d42aa00b6aa7a959e4439082f542dc33458"
TAPE_SHA = "cd667c739ca09a9766e33b3a926a05ac6d65dd4a4fe11607f07fc43198042a4b"
KEY = "W2-WARM-PERM-R1-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")


def build_rows(witness_rows):
    """The sole assignment rule. It inspects identities, edges and article metadata."""
    groups = defaultdict(list)
    sources = {}
    seen_windows = set()
    for raw in witness_rows:
        step = raw["step"]
        first = raw["four_B1_rows"][0]
        article = first["document_id"]
        source = (article, first["start"], first["end"])
        require(source not in seen_windows and step not in sources, "Repeated fitting-window origin")
        seen_windows.add(source)
        pairs = tuple(tuple(edge) for edge in raw["ordered_valid_pair_indices"])
        require(len(pairs) == raw["pair_occurrences"], "Valid ordered pair count mismatch")
        row = {"step":step, "batch_sha256":raw["batch_sha256"], "relation_sha256":raw["relation_sha256"],
               "article_id":article, "first_B1_start":first["start"], "first_B1_end":first["end"],
               "pair_indices":[list(edge) for edge in pairs], "pair_occurrences":len(pairs),
               "donor_step":None, "donor_article_id":None}
        sources[step] = row
        if pairs:
            parts = (KEY, str(step), row["batch_sha256"], row["relation_sha256"])
            groups[pairs].append((sha256("\n".join(parts).encode("utf8")).digest(), step))
    for pairs, items in groups.items():
        require(len(items)>1, "Nonempty singleton layout blocks complete derangement")
        ordered = [step for _,step in sorted(items)]
        for recipient, donor in zip(ordered, ordered[1:]+ordered[:1], strict=True):
            r, s = sources[recipient], sources[donor]
            require(recipient!=donor and r["pair_indices"]==s["pair_indices"], "Invalid donor")
            r.update(donor_step=donor, donor_article_id=s["article_id"])
    rows = [sources[step] for step in sorted(sources)]
    active = [r for r in rows if r["pair_occurrences"]]
    require(sorted(r["donor_step"] for r in active)==sorted(r["step"] for r in active), "Incomplete donor use")
    return rows


def make_plan(witness_path):
    """Load only the immutable public suffix identifier witness."""
    raw = Path(witness_path).read_bytes()
    require(digest(raw)==WITNESS_SHA, "Wrong fitting witness bytes")
    witness = json.loads(raw)
    require(witness["seed"]==209837 and witness["suffix_sha256"]==TAPE_SHA, "Wrong seed or fitting tape")
    rows = build_rows(witness["rows"])
    require([r["step"] for r in rows]==list(range(128,255)), "Wrong absolute fitting steps")
    require([r["step"] for r in rows if not r["pair_occurrences"]]==[164], "Wrong native empty step")
    payload = {"key":KEY, "witness_sha256":WITNESS_SHA, "tape_sha256":TAPE_SHA, "rows":rows}
    return {**payload,"plan_sha256":digest(canonical(payload))}


def pack(values):
    return struct.pack("<"+"f"*len(values), *values)


def detached_values(tensor, row):
    import torch
    n = row["pair_occurrences"]
    require(isinstance(tensor,torch.Tensor) and tensor.dtype==torch.float32 and tuple(tensor.shape)==(n,), "Expected native FP32 occurrence vector [P]")
    require(not tensor.requires_grad and tensor.grad_fn is None, "Teacher vector must already be detached")
    values = tuple(tensor.cpu().tolist())
    require(all(math.isfinite(v) and 0<=v<=1 for v in values), "Invalid R1 fidelity")
    same = {}
    for pair, value in zip(row["pair_indices"],values,strict=True):
        key = tuple(pair)
        v = pack([value])
        require(same.setdefault(key,v)==v, "Repeated edge has inconsistent bits")
    return values


class TargetBank:
    """Store inert FP32 values only. The live student graph stays with the caller."""
    def __init__(self, plan, values):
        self._plan = deepcopy(plan)
        self._rows = {row["step"]:row for row in self._plan["rows"]}
        self._values = dict(values)

    @classmethod
    def from_ordered(cls, plan, aligned_targets_by_absolute_step):
        payload = {k:v for k,v in plan.items() if k!="plan_sha256"}
        require(digest(canonical(payload))==plan["plan_sha256"]==EXPECTED_PLAN_SHA, "Changed permutation plan")
        rows = plan["rows"]
        require(set(aligned_targets_by_absolute_step)=={r["step"] for r in rows}, "Missing or extra teacher source")
        values = {r["step"]:detached_values(aligned_targets_by_absolute_step[r["step"]],r) for r in rows}
        bank = cls(plan, values)
        receipt = bank.receipt()
        require(receipt["vector_marginals_equal"] and receipt["edge_role_marginals_equal"], "Teacher marginal mismatch")
        require(receipt["changed_vectors"]>0, "All teacher vectors numerically unchanged")
        return bank

    def lookup(self, step, batch_sha256, relation_sha256, *, like):
        import torch
        require(step in self._rows, "Step outside fitting suffix")
        row = self._rows[step]
        require(batch_sha256==row["batch_sha256"] and relation_sha256==row["relation_sha256"], "Wrong native fitting layout")
        require(isinstance(like,torch.Tensor) and like.dtype==torch.float32 and tuple(like.shape)==(row["pair_occurrences"],),
                "Student value shape/dtype does not match native relation")
        donor = row["donor_step"]
        return torch.tensor(self._values[donor] if donor is not None else (), dtype=like.dtype, device=like.device)

    def receipt(self):
        aligned_stream = sha256()
        displaced_stream = sha256()
        marginals = [Counter(),Counter()]
        roles = [Counter(),Counter()]
        out = []
        for row in self._plan["rows"]:
            a = self._values[row["step"]]
            b = self._values[row["donor_step"]] if row["donor_step"] is not None else ()
            aval, bval = pack(a), pack(b)
            aligned_stream.update(aval)
            displaced_stream.update(bval)
            layout = tuple(tuple(p) for p in row["pair_indices"])
            for i, vector in enumerate((a,b)):
                marginals[i][layout,pack(vector)] += 1
                for slot, value in enumerate(vector):
                    roles[i][layout,slot,pack([value])] += 1
            out.append({**deepcopy(row),"aligned_values":list(a),"displaced_values":list(b),
                        "aligned_sha256":digest(aval),"displaced_sha256":digest(bval)})
        active = [r for r in out if r["pair_occurrences"]]
        return {"plan_sha256":self._plan["plan_sha256"], "active":len(active),
                "changed_vectors":sum(r["aligned_sha256"]!=r["displaced_sha256"] for r in active),
                "cross_article":sum(r["donor_article_id"]!=r["article_id"] for r in active),
                "vector_marginals_equal":marginals[0]==marginals[1], "edge_role_marginals_equal":roles[0]==roles[1],
                "aligned_stream_sha256":aligned_stream.hexdigest(), "displaced_stream_sha256":displaced_stream.hexdigest(),
                "rows":out}


# Filled from the hash-only registration and the immutable witness, before target acquisition.
EXPECTED_PLAN_SHA = "5366face1726e8544e5512311011948083c79bf62fce9c2bb6ba04b4d5a13519"
