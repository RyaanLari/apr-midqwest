"""Test the decoder amendment on complete older native cohorts and synthetic near-neighbor controls."""
import argparse
import collections
import copy
from fractions import Fraction
import hashlib
import io
import json
import math
import subprocess
import types
import zipfile

from rounding_check import ARCHIVES

PREVIOUS="2a5dcb917c82d9b3432a8d39c2c556f184eb13d6"
DIR="workstreams/quantum_extensions/language_small_effect_blinding/"


def raw(ref,name):
    return subprocess.check_output(["git","show",ref+":"+DIR+name])


def module(payload):
    result=types.ModuleType("blind_core")
    exec(compile(payload,"blind.py","exec"),result.__dict__)
    return result


def rejected(api, payload, ref):
    try:
        api.endpoint(payload, "historical", ref)
    except api.Invalid:
        return True
    return False


def run(corrected):
    old,new=(module(raw(ref,"blind.py")) for ref in (PREVIOUS,corrected))
    names=("blind.py","custody.py","export.py","receive.py","reference.json")
    source={name:hashlib.sha256(raw(corrected,name)).hexdigest() for name in names}
    assert all(raw(PREVIOUS,name)==raw(corrected,name) for name in names if name!="blind.py")
    ref=json.loads(raw(corrected,"reference.json"))
    expected=[x["id"] for x in ref["articles"]]
    prior_fail=0; intact=0; changed=0; tests=0; groups_checked=0
    for rev,path,checksum in ARCHIVES:
        payload=subprocess.check_output(["git","show",rev+":"+path])
        assert hashlib.sha256(payload).hexdigest()==checksum
        orig=zipfile.ZipFile(io.BytesIO(payload))
        groups=collections.defaultdict(list)
        for name in orig.namelist():
            if "/article-" in name and name.endswith(".json"):
                groups[name.rsplit("/",1)[0]].append(json.loads(orig.read(name)))
        for group in groups.values():
            lookup={row["article_id"]:row for row in group}
            rows=[lookup[k] for k in expected]
            vals=[r["per_article"]["total_nll"] for r in rows]
            exact=sum(map(Fraction.from_float,vals))
            total=math.fsum(vals)
            record={"arm":"historical","step":127,"owned_targets":118080,"articles":rows,
                    "nll_sum":total,"mean_nll":total/118080}
            prior_fail+=rejected(old,record,ref)
            assert new.endpoint(record,"historical",ref)==exact
            groups_checked+=1
            for r in rows:
                val=r["per_article"];flat=val["total_nll"];hier=val["documents"][0]["nll_sum"]
                if flat==hier:
                    intact+=1
                else:
                    assert math.nextafter(flat,hier)==hier
                    changed+=1
            for direction in (0.,math.inf):
                flat=vals[0]
                a=math.nextafter(flat,direction);b=math.nextafter(a,direction)
                test=copy.deepcopy(record)
                test["articles"][0]["per_article"]["documents"][0]["nll_sum"]=a
                assert new.endpoint(test,"historical",ref)==exact
                test["articles"][0]["per_article"]["documents"][0]["nll_sum"]=b
                assert rejected(new,test,ref)
                tests+=2
            for replacement in ({"valid_tokens":1},{"owned_key_sha256":"0"*64},{"nll_precision":"float32"}):
                test=copy.deepcopy(record)
                test["articles"][0]["per_article"].update(replacement)
                assert rejected(new,test,ref)
                tests+=1
    return {"original_receiver":PREVIOUS,"corrected_receiver":corrected,"private_core_file_sha256":source,
            "original_core_identity":old.sha(old.canonical({k:old.sha(raw(PREVIOUS,k)) for k in names})),
            "corrected_core_identity":new.sha(new.canonical(source)),"historical_full_28_article_endpoints":groups_checked,
            "endpoints_refused_by_original":prior_fail,"historical_exact_agreements":intact,
            "historical_one_neighbor_discrepancies":changed,"additional_signed_neighbor_and_corruption_cases":tests,
            "corrected_endpoint_revisions_to_flat_fraction":0,"new_pilot_bytes_opened":False}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("corrected_commit");args=p.parse_args()
    print(json.dumps(run(args.corrected_commit),indent=2))
