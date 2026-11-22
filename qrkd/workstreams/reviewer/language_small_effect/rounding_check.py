"""Demonstrate the native two-sum diagnostic on prior archives and exact binary64 tokens."""
from fractions import Fraction
import hashlib
import io
import json
import math
import subprocess
import zipfile

# Historical field evidence only; the new blinded pilot is absent from this list.
ARCHIVES = [
("fcc2b6813c4474941a2841548f150e8861f69775","handoff/language-utility-v1/peer/native-analysis.zip",
 "511b73f6ded9181ec9ea68aa9ad17a1bcd72c655d60e5d141381f152438522a5"),
("5f3d8d31483eb36e3f1487450f6a8ef6c82acb47","handoff/language-minilm-v1/peer/w2-l2-r1-gpu/native-analysis.zip",
 "a27a55856d3b35e91195e847db1ca9f13fc92cbfb94ec48bf64451602583e659"),
("ad1ea402164e3f173fa5996db9108fa203407b22","handoff/language-minilm-v1/peer/w2-warm-r1-suffix/native-analysis.zip",
 "783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225"),
]


def ulp_gap(flat,hier):
    if not (math.isfinite(flat) and math.isfinite(hier) and flat>=0 and hier>=0):
        raise ValueError("Nonfinite or negative accumulator")
    return abs(flat-hier)/max(math.ulp(flat),math.ulp(hier))


def historical():
    output=[]
    for ref,path,sha in ARCHIVES:
        raw=subprocess.check_output(["git","show",ref+":"+path])
        assert hashlib.sha256(raw).hexdigest()==sha
        z=zipfile.ZipFile(io.BytesIO(raw))
        gaps=[]
        for name in z.namelist():
            if not (name.endswith(".json") and "/article-" in name):continue
            r=json.loads(z.read(name))["per_article"]
            doc,=r["documents"]
            assert doc["owned_targets"]==r["valid_tokens"] and r["nll_precision"]=="float64"
            gaps.append(ulp_gap(r["total_nll"],doc["nll_sum"]))
        assert gaps and max(gaps)<=1
        output.append({"archive":ref+":"+path,"sha256":sha,"sidecars":len(gaps),
                       "strict_equality_rejections":sum(g>0 for g in gaps),"largest_gap_ulps":max(gaps)})
    return output


def synthetic():
    # Convert the genuine nonnegative binary64 tokens to exact rational numbers.
    groups=((1.,2.**-53),(2.**-53,))
    exact=sum(Fraction.from_float(x) for group in groups for x in group)
    flat=math.fsum(x for group in groups for x in group)
    hierarchy=math.fsum(math.fsum(group) for group in groups)
    assert Fraction.from_float(flat)==exact and hierarchy==1 and ulp_gap(flat,hierarchy)==1
    mut=flat
    for _ in range(5):
        mut=math.nextafter(mut,math.inf)
    assert ulp_gap(flat,mut)==5
    return {"binary64_groups":[list(g) for g in groups],"flat_hex":flat.hex(),"hierarchical_hex":hierarchy.hex(),
            "true_gap_ulps":ulp_gap(flat,hierarchy),"mutation_gap_ulps":ulp_gap(flat,mut)}


if __name__=="__main__":
    print(json.dumps({"historic":historical(),"constructive":synthetic(),"new_pilot_bytes_read":False},indent=2))
