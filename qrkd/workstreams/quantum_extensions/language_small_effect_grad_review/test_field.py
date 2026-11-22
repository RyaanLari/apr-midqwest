"""Check all shape and Gram paths using fabricated disjoint two-coordinate vectors."""
from copy import deepcopy
from math import fsum, sqrt
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from incomplete import account
from field import BASE_PROBE, HERE, digest

from field import ALL, check_grams, named_shapes, nested_groups


def field_fixture():
    leaves, groups=nested_groups()
    stats={}
    for i,(label, size) in enumerate(leaves.items()):
        base=(3+i/17, -1.25)
        aux=(.007*(i%4-1), .01)
        direct=(base[0]+aux[0]+.0001,base[1]+aux[1]-.0003)
        stats[label]=[sum(x*x for x in base),sum(x*x for x in direct),
                      sum(x*y for x,y in zip(base,direct)),sum((x-y)**2 for x,y in zip(base,direct)),
                      sum(x*x for x in aux),sum(x*y for x,y in zip(base,aux)),
                      sum((z-x-y)**2 for x,y,z in zip(base,aux,direct)),sum(v!=0 for v in aux),size]
    for label,members in groups.items():
        stats[label]=[fsum(stats[m][j] for m in members) for j in range(9)]
    out={}
    for label,(bb,dd,bd,ee,aa,ba,rr,n,size) in stats.items():
        out[label]=dict(ordinary_l2=sqrt(bb),combined_l2=sqrt(dd),combined_minus_ordinary_l2=sqrt(ee),
                        combined_relative_change=sqrt(ee/bb),ordinary_combined_cosine=bd/sqrt(bb*dd),
                        weighted_relation_l2=sqrt(aa),direct_minus_composed_l2=sqrt(rr),
                        weighted_relation_to_ordinary=sqrt(aa/bb),ordinary_relation_cosine=ba/sqrt(aa*bb),
                        f64_composed_gradient_l2=sqrt(bb+2*ba+aa),combined_equals_ordinary_on_relation_coords=0,
                        f32_composed_equals_ordinary_on_relation_coords=0,nonzero_relation_coords=int(n),
                        parameters=int(size))
    return out


class FieldTests(unittest.TestCase):
    def test_group_counts(self):
        self.assertEqual((len(named_shapes()),sum(named_shapes().values())),(76,30339456))
        self.assertEqual(len(nested_groups()[0]),39)

    def test_gradient_and_displacement(self):
        good=field_fixture()
        check_grams(good,True)
        check_grams(good,False)
        for key,value in (("parameters",30339072),("ordinary_relation_cosine",-.37),
                          ("combined_relative_change",1.),("nonzero_relation_coords",9)):
            bad=deepcopy(good)
            bad[ALL][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_grams(bad,True)

    def test_block_and_breakdown(self):
        good=field_fixture()
        for key in ("transformer.h.2","transformer.h.4.ln_2"):
            bad=deepcopy(good)
            del bad[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_grams(bad,True)

    def test_incomplete_zero_and_uncharged(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            def write(name,body):
                raw=json.dumps(body).encode()
                (base/name).write_bytes(raw)
                return digest(raw)
            prior=(HERE/"SOURCE-REVIEW.json").read_bytes()
            code=json.loads(prior)["source_sha256"]
            gate=write("gate.json",dict(execution_id=BASE_PROBE,status="authorized",source_sha256=code,
                                        independent_review_sha256=digest(prior)))
            write("observer.json",dict(gate_sha256=gate,native_pid=733,active_at_exit=0,
                                       elapsed_process_s=1.3,exit_code=1,hard_timeout=False))
            log=[dict(event="measure_begin",pid=733,gate_sha256=gate),dict(event="terminal")]
            (base/"meter.jsonl").write_bytes(b"\n".join(json.dumps(r).encode() for r in log)+b"\n")
            term=dict(status="failed",gate_sha256=gate,source_sha256=code,paired_probes=0,
                      physical_fit_target_presentations_precharged=0,applied_updates=0,
                      development_scores_read=0,error="synthetic")
            write("terminal.json",term)
            out=account(str(base),str(base/"observer.json"))
            self.assertEqual((out["verified_cells"],out["missing_cells"],out["precharged"]),(0,24,0))
            term["paired_probes"]=1
            write("terminal.json",term)
            with self.assertRaises(ValueError):
                account(str(base),str(base/"observer.json"))

    def test_directionless_and_zero(self):
        good=field_fixture()
        for r in good.values():
            r.update(ordinary_l2=0,combined_l2=0,combined_minus_ordinary_l2=0,combined_relative_change=None,
                     ordinary_combined_cosine=None)
        check_grams(good,False)
        good[ALL]["ordinary_combined_cosine"]=0
        with self.assertRaises(ValueError):
            check_grams(good,False)


if __name__=="__main__":
    unittest.main()
