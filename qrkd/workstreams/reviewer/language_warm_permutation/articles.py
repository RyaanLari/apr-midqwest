"""Reduce sealed original article totals for the registered warm correspondence diagnostic."""
import hashlib
import io
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

OLD = "ad1ea402164e3f173fa5996db9108fa203407b22:handoff/language-minilm-v1/peer/w2-warm-r1-suffix/native-analysis.zip"
OLD_SHA = "783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "language_minilm"))
from compare_endpoint import totals, CUSTODY, SENSITIVITY, contrast


def git(spec):
    return subprocess.check_output(["git", "show", spec])


def exact_band(pairs, denominator):
    with localcontext() as ctx:
        ctx.prec = 100
        diff = sum((Decimal.from_float(x)-Decimal.from_float(y) for x,y in pairs), Decimal(0))
        n = Decimal(denominator)
        return {"negative":diff<0,"zero":diff==0,"substantial_attenuation":diff<=n*Decimal("-.0100"),
                "versus_KD_band":"below" if diff<n*Decimal("-.02") else "above" if diff>n*Decimal(".02") else "within_inclusive",
                "signed_sum_exact":str(diff)}


def old_endpoints():
    data = git(OLD)
    assert hashlib.sha256(data).hexdigest() == OLD_SHA
    with ZipFile(io.BytesIO(data)) as archive:
        endpoints = {}
        for key, arm in (("ordinary","warm_ordinary_kd"),("intact","warm_sparse_r1_lambda4")):
            base = "W2-WARM-R1-SUFFIX/" + arm
            e = json.loads(archive.read(base + "/endpoint-0254.json"))
            assert e["arm"] == arm and e["step"] == 254 and len(e["articles"]) == 28
            for i, article in enumerate(e["articles"]):
                assert article == json.loads(archive.read(f"{base}/dev-step-0254/article-{i:02}.json"))
            endpoints[key] = e
        return endpoints


def compare(new, sidecars):
    assert len(sidecars)==28 and new["articles"]==sidecars and new["step"]==254
    old = old_endpoints()
    assert new["arm"] not in (old["ordinary"]["arm"],old["intact"]["arm"])
    all_ends = {"permuted":new, **old}
    population = json.loads(git(CUSTODY))
    sensitivity = json.loads(git(SENSITIVITY))["ordered_sensitivity_ids"]
    counts = {c["document_id"]:c["owned_targets"] for c in population["cases"]}
    assert len(sensitivity)==26 and sum(counts[k] for k in sensitivity)==115741
    assert len(counts)==28 and sum(counts.values())==118080
    # Global 254 is validated above; the common reducer validates original
    # article owner keys, precision, NLL totals and their NLL/PPL.
    by_arm = {k:totals(dict(e,step=127),population) for k,e in all_ends.items()}
    out = {}
    for a,b in (("permuted","intact"),("permuted","ordinary"),("intact","ordinary")):
        result = {}
        for label,ids in (("primary",list(counts)),("sensitivity",sensitivity)):
            values,base = by_arm[a],by_arm[b]
            row = contrast(ids,counts,values,base,True)
            row["leave_one_out_by_article"] = {k:math.fsum(values[j]-base[j] for j in ids if j!=k)/(row["owned"]-counts[k]) for k in ids}
            pre = exact_band([(values[k],base[k]) for k in ids],row["owned"])
            row.pop("practical_band")
            row["exact_comparison"] = {k:pre[k] for k in ("signed_sum_exact","negative","zero")}
            criterion = "substantial_attenuation" if b=="intact" else "versus_KD_band"
            row["exact_comparison"][criterion] = pre[criterion]
            result[label] = row
        out[f"{a}_minus_{b}"] = result
    return {"old_source":OLD,"old_sha256":OLD_SHA,"arm_names":{k:e["arm"] for k,e in all_ends.items()},
            "ownership":population["ordered_owner_keys_sha256"],"contrasts":out}


def selftest():
    assert exact_band([(0.,1.)],100)["substantial_attenuation"]
    assert not exact_band([(math.nextafter(1.,2.),2.)],100)["substantial_attenuation"]
    assert exact_band([(math.nextafter(1.,0.),2.)],100)["substantial_attenuation"]
    assert exact_band([(0.,2.)],100)["versus_KD_band"] == "within_inclusive"
    assert exact_band([(3.,1.)],100)["versus_KD_band"] == "within_inclusive"
    assert exact_band([(math.nextafter(3.,4.),1.)],100)["versus_KD_band"] == "above"
    assert exact_band([(0.,math.nextafter(2.,3.))],100)["versus_KD_band"] == "below"
    end = old_endpoints()["intact"]
    syn = dict(end,arm="synthetic_identity")
    ident = compare(syn,syn["articles"])
    for label in ("primary","sensitivity"):
        p = ident["contrasts"]["permuted_minus_intact"][label]
        assert p["exact_comparison"]["zero"] and p["tied"]==p["articles"] and not p["exact_comparison"]["substantial_attenuation"]
        assert set(p["leave_one_out_by_article"].values()) == {0.}
    print("Boundary, orientation, historical custody and identity checks passed.")


if __name__=="__main__":
    selftest()
