"""Check that corrupted authentic-field projections fail even after recomputing their local hashes."""
import argparse
import copy
import gzip
import json
from unittest.mock import patch
import field
from custody import blob,digest

def probe(p,inventory,source,mutate,reason):
    test=copy.deepcopy(p)
    mutate(test)
    for item in test["arms"]:
        item["applied_numerator_sha256"]=field.fingerprint(item["records"])
        item["attempt_audit_sha256"]=field.fingerprint(item["attempt_audit"])
    raw=gzip.compress(json.dumps(test,separators=(",",":")).encode(),mtime=0)
    with patch.object(field,"inventory",return_value=inventory),patch.object(field,"load",return_value=source):
        try:
            field.run(raw,digest(raw))
        except ValueError as ex:
            if reason not in str(ex):
                raise
            return str(ex)
    raise AssertionError("Corrupt projection passed: "+reason)

def faults(raw):
    p=json.loads(gzip.decompress(raw))
    inv=field.inventory(); source=field.load(field.TAPE,"workstreams/tensor_networks/language_small_effect_roster/tape.json")
    def change_step(field_name,value):
        return lambda doc: doc["arms"][0]["attempt_audit"][46].__setitem__(doc["attempt_audit_schema"].index(field_name),value)
    def dup(doc):
        doc["arms"][0]["attempt_audit"][46][2]=doc["arms"][0]["attempt_audit"][45][2]
    def loss(doc):
        doc["arms"][0]["records"][46][0]+=1.
    def recovery(doc):
        c=next(a for a in doc["arms"] if a["seed"]==176950108 and a["arm"]==field.KD)
        c["attempt_audit"][31][3]="first_job"
    tests=[("Adam cursor advanced twice",change_step("adam_step_after",48),"Step cursor"),
           ("AMP skip admitted as a fit",change_step("outcome","amp_skip"),"Verified native application"),
           ("Same-count wrong fit batch",change_step("batch_sha256","0"*64),"Wrong registered optimizer tape"),
           ("One duplicate relation occurrence omitted",change_step("pair_occurrences",2),"Ordered relation occurrences"),
           ("Duplicate physical precharge",dup,"Missing/repeated physical precharge"),
           ("Recovered first new step given wrong Job",recovery,"Unexpected physical execution"),
           ("Recorded CE altered against native objective",loss,"Native objective mis-reconstructed")]
    return {name:probe(p,inv,source,f,expected) for name,f,expected in tests}

if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("commit");pa.add_argument("path");pa.add_argument("sha256")
    a=pa.parse_args()
    raw=blob(a.commit,a.path)
    assert digest(raw)==a.sha256
    print(json.dumps(faults(raw),indent=2))
