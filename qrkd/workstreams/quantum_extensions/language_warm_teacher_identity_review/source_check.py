"""Exercise the exact producer contraction and verify source custody without loading models."""
import hashlib
import json
import math
from types import ModuleType
import psutil
from check import fixture, previous, raw

P="3e56bed815446238871e9485954eeffe118dd09d"
D="workstreams/tensor_networks/language_warm_teacher_identity/"


def run():
    m=ModuleType("producer_permutations")
    data=raw(P,D+"permutations_r1.py");capture=raw(P,D+"capture.py")
    assert hashlib.sha256(data).hexdigest()=="8519c4c111fe5c761bf5588a7a4e51a10eaf62c94446e418d4f45e20e7683445"
    assert hashlib.sha256(capture).hexdigest()=="aee6007838f6b2cda3a92615dca96e3b5d75b15e6b9e60789d7b18ce4088b7cc"
    exec(compile(data,D+"permutations_r1.py","exec"),m.__dict__)
    def same(x,y):
        assert (x is None and y is None) or math.isclose(x,y,abs_tol=2e-13,rel_tol=2e-13)
    def compare(h,s,t,reference,stats):
        inputs={"anchors":[{"gram":a.tolist(),"student":b.tolist(),"teacher":c.tolist()} for a,b,c in zip(h,s,t,strict=True)]}
        expr=m.evaluate(inputs)
        assert expr["permutation_count"]==24 and expr["full_derangements"]==9
        for theirs,ours in zip(expr["permutations"],reference,strict=True):
            assert tuple(theirs["assign"])==ours["permutation"] and theirs["fixed"]==ours["n_fixed"]
            same(theirs["mean_cosine"],ours["score"])
            for got,want in zip(theirs["anchors"],ours["anchors"],strict=True):
                for a,b in (("ordinary_l2","base_norm"),("relation_l2","norm"),("cosine","cosine"),("ratio_to_ordinary","ratio"),("dot","dot")):
                    same(got[a],want[b])
        if stats["rank"] is None:
            assert expr["undefined_scores"]==24 and "identity_rank_interval" not in expr
            return
        assert expr["identity_rank_interval"]==stats["rank"] and expr["identity_tie_count"]==1
        same(expr["identity_minus_derangement_mean"],stats["delta"])
        # Identity replay rejects the wrong residual sign and a changed full-gradient norm.
        old={"anchors":[{"full":{"ordinary_l2":a["base_norm"],"relation_lambda4_l2":a["norm"],"signed_cosine":a["cosine"]}} for a in reference[0]["anchors"]]}
        m.evaluate(inputs,old)
        for field in ("relation_lambda4_l2","signed_cosine"):
            item=old["anchors"][0]["full"]; original=item[field]
            item[field]*=(-1 if field=="signed_cosine" else 1.0002)
            try:m.evaluate(inputs,old)
            except ValueError:pass
            else:raise AssertionError("Changed historical baseline was accepted")
            item[field]=original
    return dict(source=P,exercised=fixture(compare),historical=previous(),
                tested_negative_controls=["zero Gram norm via dependent Jacobians","reversed historical signed cosine","historical auxiliary norm outside bound"])


if __name__=="__main__":
    psutil.Process().cpu_affinity([1])
    print(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False))
