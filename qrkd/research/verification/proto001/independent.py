"""Independent synthetic references for the prospective comparison protocol."""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from fractions import Fraction


def bucket(salt: str, dataset: str, group: str) -> int:
    # Integer multiplication avoids rounding near a bucket boundary.
    key = json.dumps([salt, dataset, group], ensure_ascii=False, separators=(",", ":"))
    unsigned = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big")
    return (10_000 * unsigned) >> 32


def content_key(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def components(records):
    """Group content/provenance by explicit transitive graph traversal."""
    neighbors = {}
    for digest, provenance in records:
        content = ("content", digest)
        neighbors.setdefault(content, set())
        if provenance is not None:
            group = ("provenance", provenance)
            neighbors[content].add(group)
            neighbors.setdefault(group, set()).add(content)
    pending = set(neighbors)
    assignment = {}
    while pending:
        frontier = [pending.pop()]
        group = set(frontier)
        while frontier:
            additions = neighbors[frontier.pop()] & pending
            pending.difference_update(additions)
            group.update(additions)
            frontier.extend(additions)
        contents = [name for kind, name in group if kind == "content"]
        representative = min(contents)
        assignment.update({name: representative for name in contents})
    return assignment


def t7_cdf(x: float) -> float:
    """Integrate cos(theta)^6 after x=sqrt(7)*tan(theta)."""
    theta = math.atan(x / math.sqrt(7))
    integral = (10 * theta + 7.5 * math.sin(2 * theta) + 1.5 * math.sin(4 * theta)
                + math.sin(6 * theta) / 6)
    return 0.5 + integral / (10 * math.pi)


def critical_value(family_size: int, alpha: float = 0.05) -> float:
    if family_size < 1:
        raise ValueError("A comparison family must contain at least one test")
    target = 1 - alpha / (2 * family_size)
    lo, hi = 0.0, 1.0
    while t7_cdf(hi) < target:
        hi *= 2
    for _ in range(80):
        midpoint = (lo + hi) / 2
        if t7_cdf(midpoint) < target:
            lo = midpoint
        else:
            hi = midpoint
    return (hi + lo) / 2


def paired_interval(differences, family_size: int):
    differences = [Fraction(str(value)) for value in differences]
    count = len(differences)
    if count != 8:
        raise ValueError("This independently integrated reference is for eight paired seeds")
    mean = sum(differences) / count
    variance = sum((value - mean) ** 2 for value in differences) / (count - 1)
    radius = critical_value(family_size) * math.sqrt(variance / count)
    return float(mean), float(mean) - radius, float(mean) + radius
