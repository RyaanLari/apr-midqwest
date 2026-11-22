"""Boundary regression grid for prospectively amended P1."""
import json
import math
from rules import DESIGN, compare

seeds=DESIGN["confirmation_seeds"]


def one(metric, candidate, reference):
    name = "mnist_kd_trial" if metric == "vision" else "wikitext2_kd_trial"
    return compare("C01", name, metric, dict.fromkeys(seeds,candidate), dict.fromkeys(seeds,reference))


def main():
    output=[]
    for met,base,delta in [("vision",.5,.01),("vision",.25,.01),("language",2.0,.02)]:
        orientation=1 if met=="vision" else -1
        for side in [-1,1]:
            center=base+orientation*side*delta
            for probe in [math.nextafter(center,-math.inf),center,math.nextafter(center,math.inf)]:
                row=one(met,probe,base)
                assert row["decision"]=="practical_equivalence"
                assert row["decision_bounds"]==[side*delta,side*delta]
                output.append(row["decision"])
            inside=one(met,center-orientation*side*1e-11,base)
            outside=one(met,center+orientation*side*1e-11,base)
            assert inside["decision"]=="practical_equivalence"
            assert outside["decision"]==("material_benefit" if side==1 else "material_harm")
            output.extend([inside["decision"],outside["decision"]])
    assert one("vision",51/100,50/100)["decision"]=="practical_equivalence"
    assert one("vision",50/100,51/100)["decision"]=="practical_equivalence"
    assert one("language",1.02,1.00)["decision"]=="practical_equivalence"
    assert one("language",1.00,1.02)["decision"]=="practical_equivalence"
    # Mean zero symmetric seed perturbations give a chosen positive halfwidth.
    amplitude=.002
    half=3.3352949398170852*amplitude/math.sqrt(7)
    patterns=[]
    for side in (-1,1):
        for endpoint in ("lo","hi"):
            offset=side*.01+(half if endpoint=="lo" else -half)
            scores={s:.5+offset+(-amplitude if k%2 else amplitude) for k,s in enumerate(seeds)}
            row=compare("C01","mnist_kd_trial","vision",scores,dict.fromkeys(seeds,.5))
            assert row["decision_bounds"][0 if endpoint=="lo" else 1]==side*.01
            expected = {(-1,"lo"):"practical_equivalence",(-1,"hi"):"excludes_material_benefit",
                        (1,"lo"):"unresolved",(1,"hi"):"practical_equivalence"}[side,endpoint]
            assert row["decision"]==expected
            patterns.append([side,endpoint,expected])
    try:
        one("language",1e15,1e15)
    except ValueError as e:
        assert "resolution" in str(e)
    else:
        raise AssertionError("Large-ulp metric accepted")
    print(json.dumps({"constant_endpoint_cases":len(output)+4,"variable_endpoint_cases":patterns,
                      "extreme_ulp":"rejected","accuracy_tolerance":one("vision",.51,.5)["boundary_tolerance"]},
                     indent=2))


if __name__=="__main__":
    main()
