"""Check selected QRKD manuscript cells and reconcile the authors' aggregates.

Run from the repository root. The revised cells are an independent reading
of the indexed primary PDF, whose current live endpoint requires human
verification. Values are reported manuscript numbers, never training outputs.
"""
import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from statistics import mean

from bs4 import BeautifulSoup

ROLE = Path(__file__).resolve().parent
V1_HTML_HASH = "adf886aa61e77435d8a3deeca42069572648e592561d4cce267bb9b44d95b57f"
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def extract_v1(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != V1_HTML_HASH:
        raise ValueError("Expected the independently frozen arXiv v1 HTML bytes")
    doc = BeautifulSoup(raw, "html.parser")
    for node in doc.find_all("annotation"):
        node.decompose()

    def cells(table):
        return [[cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"])]
                for row in doc.find(id=table).select("tr")]

    answer = {}
    for key, table in (("mnist", "S4.T1"), ("cifar10", "S4.T2")):
        rows = cells(table)
        test = next(row.index("Test ↑") for row in rows if "Test ↑" in row)
        answer[key] = {row[0]: NUMBER.findall(row[test]) for row in rows
                       if row[0] in ("F. scratch", "KD", "RKD", "QRKD", "QRKD-A", "QRKD-D", "QRKD-Q")}
    for key, table in (("fidelity", "S4.T3"), ("projected", "S4.T4")):
        rows = cells(table)
        answer[key] = {method: [NUMBER.search(row[rows[0].index(method)]).group()
                                for row in rows[1:4]]
                       for method in ("Teacher", "FT", "KD", "QRKD", "QRKD-Q")}
        answer[key]["printed_Q_norm_avg"] = NUMBER.search(rows[5][-1]).group()
    return answer


def norm(values, teacher):
    return mean(Decimal(x) / Decimal(t) for x, t in zip(values, teacher))


def difference_bounds(left, right, teacher):
    # Allow every printed PPL, including the teacher, half a last-place unit.
    # For each dataset both methods divide by the same positive teacher PPL.
    half = Decimal("0.00005")
    intervals = []
    for left_i, right_i, t_i in zip(left, right, teacher):
        delta = Decimal(left_i) - Decimal(right_i)
        teacher_i = Decimal(t_i)
        corners = [(delta + twice * half) / (teacher_i + sign * half)
                   for twice in (-2, 2) for sign in (-1, 1)]
        intervals.append((min(corners), max(corners)))
    return [mean(edge) for edge in zip(*intervals)]


def audit(v1, revised):
    outcomes = {}
    for version, table in (("arxiv_v1", v1["fidelity"]), ("openreview_indexed", revised["fidelity"])):
        q = table["QRKD-Q"]
        teacher = table["Teacher"]
        n_q = norm(q, teacher)
        if abs(n_q - Decimal(table["printed_Q_norm_avg"])) > Decimal("0.00005"):
            raise AssertionError("Norm. Avg cell fails arithmetic on the displayed per-dataset entries")
        bounds = difference_bounds(table["FT"], q, teacher)
        outcomes[version] = {
            "mean_Q_PPL_from_displayed_cells": str(mean(map(Decimal, q))),
            "mean_Q_teacher_ratio_from_displayed_cells": str(n_q),
            "mean_FT_minus_Q_teacher_ratio_rounding_interval": list(map(str, bounds)),
        }
    q_gain = Decimal(revised["printed_Q_norm_gain"])
    bounds = list(map(Decimal, outcomes["openreview_indexed"]["mean_FT_minus_Q_teacher_ratio_rounding_interval"]))
    assert q_gain - Decimal("0.00005") > bounds[1]
    assert revised["prose_Q_PPL"] == v1["fidelity"]["QRKD-Q"]
    assert revised["prose_Q_norm_avg"] == v1["fidelity"]["printed_Q_norm_avg"]
    assert revised["projected_Q"] == v1["projected"]["QRKD-Q"]
    cifar_gain = Decimal(revised["cifar_full"]) - Decimal(revised["cifar_scratch"])
    assert cifar_gain + Decimal("0.01") < Decimal(revised["cifar_printed_gain"]) - Decimal("0.005")
    outcomes["openreview_indexed"]["cifar_full_minus_scratch_percentage_points"] = str(cifar_gain)
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, default=ROLE / "cache/arxiv-v1.html")
    args = parser.parse_args()
    v1 = extract_v1(args.html)
    revised = json.loads((ROLE / "src001_revised_cells.json").read_text(encoding="utf-8"))
    print(json.dumps({"v1_table_extraction": v1, "arithmetic": audit(v1, revised)}, indent=2))
