"""Historical student numerators and model-free, adverse logit and ownership fixtures."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import struct
import subprocess
from zipfile import ZipFile

from raw_logits_oracle import verify

HERE=Path(__file__).resolve().parent
COLD="8660be244091e341bbc699ef3a49d2d031a11257:handoff/language-utility-v1/peer/trials/ordinary_kd/endpoint-0127.json"
COLD_SHA="53a4b6762891f6c7e885bdee0ce42317d4c29d4713ecef751f5484f27f88e50d"
WARM="ad1ea402164e3f173fa5996db9108fa203407b22:handoff/language-minilm-v1/peer/w2-warm-r1-suffix/native-analysis.zip"
WARM_SHA="783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225"
EXCLUDE={"wikitext2:dev:row3141","wikitext2:dev:row3266"}


def blob(ref, expected):
    raw=subprocess.check_output(["git","show",ref])
    assert sha256(raw).hexdigest()==expected
    return raw


def key_sha(keys):
    return sha256(json.dumps(keys,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def article_totals(rows):
    n=sum(x["owned"] for x in rows); s=math.fsum(x["nll_sum"] for x in rows)
    return {"articles":len(rows),"owned":n,"nll_sum":s,"mean_nll":s/n,"ppl":math.exp(s/n)}


def archive_ordinary(owners):
    with ZipFile(BytesIO(blob(WARM,WARM_SHA))) as z:
        hot=z.read("W2-WARM-R1-SUFFIX/warm_ordinary_kd/endpoint-0254.json")
    cold=blob(COLD,COLD_SHA)
    data={}
    for buf,label,step in ((cold,"cold_ordinary_kd",127),(hot,"warm_ordinary_kd",254)):
        e=json.loads(buf); assert e["step"]==step
        mapped=[]
        for ref,row in zip(owners["articles"],e["articles"],strict=True):
            doc=ref["id"]; n=ref["owned"];part=row["per_article"]
            assert row["article_id"]==doc and row["dev_ids_sha256"]==owners["owners_28_sha256"]
            assert part["owned_key_sha256"]==key_sha([(doc,j) for j in range(1,n+1)])
            assert part["valid_tokens"]==n and part["nll_precision"]=="float64"
            side,=part["documents"]
            assert side["id"]==doc and side["owned_targets"]==n
            assert math.isclose(side["nll_sum"],part["total_nll"],rel_tol=1e-13,abs_tol=1e-9)
            mapped.append({"id":doc,"owned":n,"nll_sum":part["total_nll"]})
        all_=article_totals(mapped);alt=article_totals([x for x in mapped if x["id"] not in EXCLUDE])
        assert (all_["owned"],alt["owned"])==(118080,115741)
        assert math.isclose(all_["nll_sum"],e["nll_sum"],rel_tol=1e-13) and abs(all_["mean_nll"]-e["mean_nll"])<1e-12
        data[label]={"endpoint_sha256":sha256(buf).hexdigest(),"by_article":mapped,"primary_28":all_,"sensitivity_26":alt}
    return data


def expect_rejection(call):
    try: call()
    except ValueError: return True
    raise AssertionError("Perturbed witness was accepted")


def fixtures():
    out={}
    for dtype,fmt in (("float16","e"),("float32","f")):
        # Two distinct non-max tokens plus 50,255 equal tails. Closed-form normalizer.
        vals=[-90.0]*50257;vals[7]=401.5;vals[8]=399.25
        raw=struct.pack("<"+str(len(vals))+fmt,*vals);log_z=401.5+math.log1p(math.exp(-2.25)+50255*math.exp(-491.5))
        s={"byte_sha256":sha256(raw).hexdigest(),"target_logit":vals[8],"log_z":log_z,"nll":log_z-vals[8]}
        row=verify(raw,dtype,8,s)
        wrong_normalizer=dict(s,log_z=log_z+.2)
        wrong_nll=dict(s,nll=s["nll"]+.01)
        out[dtype]={"closed_form_nll":s["nll"],"nll_abs_error":row["nll_abs_error"],
            "rejected_wrong_shifted_token":expect_rejection(lambda:verify(raw,dtype,7,s)),
            "rejected_wrong_normalizer":expect_rejection(lambda:verify(raw,dtype,8,wrong_normalizer)),
            "rejected_wrong_scored_nll":expect_rejection(lambda:verify(raw,dtype,8,wrong_nll)),
            "rejected_short_raw_vector":expect_rejection(lambda:verify(raw[:-2],dtype,8,s))}
    # The same absolute target can be valid context in multiple windows but owned exactly once.
    owners=[]
    for start,end,first in [(0,128,1),(64,192,128),(72,200,192)]:
        for j in range(first,end):
            assert start<=j-1<end-1
            owners.append(j)
    assert owners==list(range(1,200))
    extra=127 # present as context of the second window, already owned in the first.
    assert 64<extra<192 and extra<128 and len(set(owners+[extra]))!=len(owners+[extra])
    out["overlapping_context_negative"]=True
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--owners",type=Path,default=HERE/"owners.json");p.add_argument("--output",type=Path)
    a=p.parse_args();r={"oracle":fixtures(),"cold_source":COLD,"warm_source":WARM,
                        "controls":archive_ordinary(json.loads(a.owners.read_bytes()))}
    if a.output:
        with a.output.open("xb") as f:f.write((json.dumps(r,indent=2)+"\n").encode())
    print(json.dumps({k:[v["primary_28"],v["sensitivity_26"]] for k,v in r["controls"].items()}))
