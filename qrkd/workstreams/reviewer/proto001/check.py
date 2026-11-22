"""Synthetic known answers for PROTO-001. Does not read corpus or model data."""
import hashlib
import json
import math
from collections import Counter
from rules import DESIGN, allocation, bucket, choose, compare, score, select_ids, text_key, verify_evaluated_ids


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Accepted invalid input")


def main():
    key = lambda i: hashlib.sha256(str(i).encode()).hexdigest()
    assert text_key("  CAFÉ\n Straße ") == text_key("cafe\u0301  strasse")
    rejects(text_key, " \n ")
    rows = [{"id":str(i),"content":key(i),"split":"test"} for i in range(500)]
    rows.extend([{"id":"dup","content":key(7),"split":"train","provenance":["p:7"]},
                 {"id":"linked","content":key(13),"split":"test","provenance":["p:7","p:13"]},
                 {"id":"last","content":key(33),"split":"test","provenance":["p:13"]}])
    allocation_map = allocation("mnist", iter(rows))
    assert allocation_map == allocation("mnist", reversed(rows))
    representative = min(map(key,[7,13,33]))
    assert all(allocation_map[i] == {"component":representative,"lane":"excluded_known_overlap"}
               for i in ["7","13","33","linked","last"])
    assert allocation_map["dup"]["lane"] in {"dev","train"}
    rejected = rows + [rows[0].copy()]
    rejects(allocation,"mnist",rejected)
    counts = Counter(r["lane"] for r in allocation_map.values())
    selected = {lane:select_ids(allocation_map,"mnist",lane,32)
                for lane in ("rep","core","extension","transfer")}
    assert all(len(x) == 32 for x in selected.values())
    aggregate = [i for ids in selected.values() for i in ids]
    assert len(set(aggregate)) == 128
    verify_evaluated_ids(aggregate,reversed(aggregate))
    rejects(verify_evaluated_ids,aggregate,aggregate[:-1])
    rejects(verify_evaluated_ids,aggregate,aggregate+[aggregate[0]])
    rejects(verify_evaluated_ids,[],[])
    salts = DESIGN["membership"]
    for i in range(500):
        payload = '["'+salts["official_test_salt"]+'","mnist","'+key(i)+'"]'
        number = int(hashlib.sha256(payload.encode()).hexdigest()[:8], 16)
        assert bucket(salts["official_test_salt"],"mnist",key(i)) == 10000*number//4294967296
    assert score("language",[(8,2),(1,1)]) == 3
    assert score("vision",[(3,4),(9,12)]) == .75
    rejects(score,"vision",[(7,4)])
    rejects(score,"language",[(0,0)])
    assert set(DESIGN["development_seeds"]).isdisjoint(DESIGN["confirmation_seeds"])
    assert set(DESIGN["replication"]["vision_seeds"]).isdisjoint(DESIGN["confirmation_seeds"])
    seeds = DESIGN["confirmation_seeds"]
    base = dict.fromkeys(seeds,1.5)
    candidate = {k:1.5-(i+1)/100 for i,k in enumerate(seeds)}
    paired = compare("C01","wikitext2_kd_trial","language",candidate,base)
    expected_sd = math.sqrt(.0006)
    assert abs(paired["mean"]-.045) < 1e-14 and abs(paired["sd"]-expected_sd)<1e-14
    assert abs(paired["halfwidth"]-3.3352949398170852*expected_sd/math.sqrt(8))<1e-13
    assert paired["decision"]=="unresolved"
    classifications = {}
    for diff,decision in ((.04,"material_benefit"),(-.04,"material_harm"),(0,"practical_equivalence")):
        pred = dict.fromkeys(seeds,1.5-diff)
        observed = compare("C01","wikitext2_kd_trial","language",pred,base)["decision"]
        assert observed == decision
        classifications[str(diff)] = observed
    rejects(compare,"C01","mnist_kd_trial","language",candidate,base)
    rejects(compare,"C01","wikitext2_kd_trial","language",{seeds[0]:1},base)
    rejects(compare,"C01","wikitext2_kd_trial","language",dict.fromkeys(seeds,float("nan")),base)
    ds = DESIGN["development_seeds"]
    two = dict.fromkeys(ds,.8)
    assert choose([("b",1,two),("a",1,two),("c",0,two),("x",2,{ds[0]:1})],"vision")==("c",0)
    assert all(len(DESIGN["confirmation"]["comparison_ids"][q])==m
               for q,m in DESIGN["confirmation"]["families"].items())
    print(json.dumps({"input":"synthetic ID and metric fixtures only","unique_test_content":500,
        "counts":dict(sorted(counts.items())),"retained_ranked_ids":len(aggregate),
        "selected_id_digest":hashlib.sha256(json.dumps(aggregate).encode()).hexdigest(),
        "paired_known_answer":paired,"classifications":classifications,
        "negative_controls":"duplicate ID, missing/extra scored key, empty, metric mismatch, missing seed and NaN rejected"},
        indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
