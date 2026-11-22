"""Rebuild versioned table cells and test arithmetic using displayed rounding intervals."""
import argparse
import hashlib
import json
import re
from decimal import Decimal as D
from pathlib import Path

from bs4 import BeautifulSoup

VISION = ["F. scratch", "KD", "RKD", "QRKD", "QRKD-A", "QRKD-D", "QRKD-Q", "Teacher"]
LANGUAGE = ["Teacher", "FT", "KD", "RKD", "QRKD", "QRKD-A", "QRKD-D", "QRKD-Q"]
V_METRICS = ["Train", "Test", "Acc. Gap", "T&S Gap", "Dist. Gain"]
L_METRICS = ["WikiText-2", "Penn Treebank", "IMDB", "Avg", "Norm. Avg", "Norm. T&S Gap", "Norm. Dist. Gain"]
NUMBER = r"-?\d+(?:\.\d+)?|-"
COEFF = ["alpha", "beta", "gamma_d", "gamma_a", "omega", "nqubit"]

def cells(text):
    parts = re.findall(NUMBER, text)
    if len(parts) == 2:
        return " ± ".join(parts)
    if len(parts) != 1:
        raise ValueError("Unexpected numeric cell: " + text)
    return parts[0]

def arxiv_tables(path):
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for math in soup.find_all("math"):
        math.replace_with(math["alttext"])
    def rows(anchor):
        return [[c.get_text(" ", strip=True) for c in r.select("th,td")]
                for r in soup.find(id=anchor).select("tr")]
    tables = {}
    for i in [1, 2, 3, 4]:
        data = rows(f"S4.T{i}")
        if i <= 2:
            assert [row[0] for row in data[2:]] == VISION
            tables[f"T{i}"] = {r[0]: dict(zip(V_METRICS, map(cells, r[1:]), strict=True)) for r in data[2:]}
        else:
            assert data[0][1:] == LANGUAGE
            assert all(label in row[0] for row, label in zip(data[1:], L_METRICS, strict=True))
            tables[f"T{i}"] = {m: {k: cells(row[j+1]) for row, k in zip(data[1:], L_METRICS, strict=True)}
                                for j, m in enumerate(LANGUAGE)}
    settings = {}
    for family, anchor in [("CNN", "A3.T6"), ("GPT", "A3.T7")]:
        matrix = rows(anchor)
        assert matrix[0][1:]== (VISION[:-1] if family == "CNN" else LANGUAGE[1:])
        settings[family] = {key: row[1:] if len(row) == 8 else row[1:] * 7
                            for key, row in zip(COEFF, matrix[5:], strict=True)}
    return tables, settings

def revised_tables(path):
    lines = json.loads(path.read_bytes())["lines"]
    tables = {}
    for table, line, dataset in [("T1","389","MNIST"), ("T2","391","CIFAR-10")]:
        data, teacher = lines[line].split(f" {dataset} (L = 2) N Teacher | ")
        columns = data.split(" | ")[1:]
        assert len(columns) == len(V_METRICS)
        result = {m: {} for m in VISION}
        for j,(key, column) in enumerate(zip(V_METRICS, columns)):
            pattern = r"\d+\.\d+ ± \d+\.\d+" if j < 2 else NUMBER
            values = re.findall(pattern, column)
            for m, value in zip(VISION[:-1], values, strict=True):
                result[m][key] = value
        result["Teacher"] = dict(zip(V_METRICS, teacher.split(" | "), strict=True))
        tables[table] = result
    for table, start in [("T3",421), ("T4",432)]:
        individual = lines[str(start)].split(" ---")[0].split(" | ")[1:]
        aggregates = lines[str(start+1)].split(" | ")[1:]
        result = {}
        for m, a, b in zip(LANGUAGE, individual, aggregates, strict=True):
            assert a.startswith(m+" ") and b.startswith(m+" ")
            result[m] = dict(zip(L_METRICS, re.findall(NUMBER, a[len(m):]+" "+b[len(m):]), strict=True))
        tables[table] = result
    settings = {}
    for family, starts in [("CNN",[899,908,917,926,935,943]), ("GPT",[983,986,995,1004,1013,1021])]:
        settings[family] = {}
        for key, start in zip(COEFF, starts, strict=True):
            if family == "GPT" and key == "alpha":
                values = [lines[str(start)]] * 7
            else:
                values = [lines[str(n)] for n in range(start,start+7)]
            settings[family][key] = values
    return tables, settings

def bounds(v, radius):
    center = D(v.split(" ± ")[0])
    return center-radius, center+radius

def arithmetic(versions):
    issues, counts = [], 0
    def check(version, table, method, metric, reported, expected, radius):
        nonlocal counts
        if reported == "-":
            return
        counts += 1
        observed = bounds(reported, radius)
        if expected[1] < observed[0] or observed[1] < expected[0]:
            issues.append({"version":version,"table":table,"method":method,"metric":metric,
                           "printed":reported, "from_printed_centers":str((expected[0]+expected[1])/2),
                           "expected_interval":[str(x) for x in expected]})
    def minus(a,b):
        return a[0]-b[1], a[1]-b[0]
    def mean(xs):
        return tuple(sum(x[i] for x in xs)/len(xs) for i in [0,1])
    for v, tables in versions.items():
        for t, methods in tables.items():
            if t in ["T1","T2"]:
                r = D("0.005")
                for m,row in methods.items():
                    test = bounds(row["Test"],r)
                    quantities = {
                        "Acc. Gap": minus(bounds(row["Train"],r),test),
                        "T&S Gap": minus(bounds(methods["Teacher"]["Test"],r),test),
                        "Dist. Gain": minus(test,bounds(methods["F. scratch"]["Test"],r))}
                    for key, expected in quantities.items():
                        check(v,t,m,key,row[key],expected,r)
            else:
                r = D("0.00005")
                for m,row in methods.items():
                    vals = [bounds(row[k],r) for k in L_METRICS[:3]]
                    refs = [bounds(methods["Teacher"][k],r) for k in L_METRICS[:3]]
                    norm = mean([(a[0]/b[1],a[1]/b[0]) for a,b in zip(vals,refs)])
                    quantities = {"Avg":mean(vals),"Norm. Avg":norm,
                                  "Norm. T&S Gap":minus(bounds(row["Norm. Avg"],r),(D(1),D(1))),
                                  "Norm. Dist. Gain":minus(bounds(methods["FT"]["Norm. Avg"],r),bounds(row["Norm. Avg"],r))}
                    for key, expected in quantities.items():
                        check(v,t,m,key,row[key],expected,r)
    return counts, issues

def run(artifact):
    hashes = json.loads((artifact/"retrieval.json").read_bytes())
    for rec in hashes:
        if "path" in rec:
            assert hashlib.sha256((artifact/rec["path"]).read_bytes()).hexdigest()==rec["sha256"]
    original, s1 = arxiv_tables(artifact/"S01.html")
    revised, s2 = revised_tables(artifact/"S02-index-tables.json")
    differences = []
    cell_count = 0
    for t, methods in original.items():
        for m, row in methods.items():
            for metric, before in row.items():
                cell_count += 1
                after = revised[t][m][metric]
                if before != after:
                    differences.append([t,m,metric,before,after])
    versions = {"S01":original,"S02-index":revised}
    n, issues = arithmetic(versions)
    return {"cell_count_per_version":cell_count,"versions":versions,
            "coefficients_and_qubits":{"S01":s1,"S02-index":s2},
            "changed_cells_table_method_metric_S01_S02":differences,
            "arithmetic_checks":n,"arithmetic_incompatible_at_display_precision":issues}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_directory",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result = run(args.artifact_directory)
    out = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_bytes(out.encode("utf-8"))
    else:
        print(out, end="")
