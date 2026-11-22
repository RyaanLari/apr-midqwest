"""Strict two-pass checkpoint-32 receipt validation for a closed six-pair native study.

The caller must authenticate the six pair seals, all complete.json files, the grant, roster and the closing Job first.
This reader then verifies *all* original byte digests before decoding the first scientific endpoint.
"""
from hashlib import sha256
import json
import math

from analysis import evaluate,reference
from roster_review import ARMS, audit


def require(value, label):
    if not value:
        raise ValueError(label)


def decode(raw):
    def pairs(items):
        result=dict(items)
        require(len(items)==len(result),"Duplicate JSON fields")
        return result
    def invalid(_):
        raise ValueError("Nonfinite JSON")
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)


def sha(raw):
    return sha256(raw).hexdigest()


def parse_article(raw, reference, panel):
    obj=decode(raw)
    require(obj["article_id"]==reference["id"] and obj["dev_ids_sha256"]==panel,"Article ID or owner universe")
    evidence=obj["per_article"]
    doc,=evidence["documents"]
    n=reference["owned"]
    require(evidence["valid_tokens"]==n and doc["owned_targets"]==n and doc["id"]==reference["id"] and
            evidence["owned_key_sha256"]==reference["keys"] and evidence["nll_precision"]=="float64" and
            evidence["attention_execution"]=="independent right-padded public causal rows","Native prediction mask")
    flat=evidence["total_nll"]
    window=doc["nll_sum"]
    require(all(type(x) in (int,float) and x>=0 and math.isfinite(x) for x in (flat,window)) and
            (flat==window or math.nextafter(flat,window)==window),"Flat vs windowed accumulator")
    if "mean_nll" in evidence:
        require(math.isclose(evidence["mean_nll"],flat/n,rel_tol=4e-14,abs_tol=2e-15),"Native mean")
    return obj,flat


def after_closure(roster, member_list, grab, *, science=decode):
    """Member rows are hash-bound by the prior native gate. No score enters a result before all 12 have been checked."""
    _,articles=reference()
    expected=[(r["master_seed"],arm) for r in roster for arm in r["arm_order"]]
    require(len(roster)==6 and len(expected)==12 and len(set(expected))==12 and
            all(set(r["arm_order"])==set(ARMS) for r in roster) and
            [(c["seed"],c["arm"]) for c in member_list]==expected,"Incomplete six-pair native closure")
    raw_members=[]
    seen_paths=set()
    for c in member_list:
        require(len(c["articles"])==28 and [m["id"] for m in c["articles"]]==[a["id"] for a in articles],
                "Incomplete article custody")
        specs=[(c["endpoint_path"],c["endpoint_sha256"])]+[(m["path"],m["sha256"]) for m in c["articles"]]
        allbytes=[]
        for path,pinned in specs:
            require(path not in seen_paths,"A scientific byte location was reused")
            seen_paths.add(path)
            raw=grab(path)
            require(sha(raw)==pinned,"A sealed scientific byte string changed")
            allbytes.append(raw)
        raw_members.append(allbytes)
    # Now the 336 original article bytes and 12 endpoint summaries have all passed immutable membership.
    by_seed={}
    for c,raws in zip(member_list,raw_members,strict=True):
        endpoint=science(raws[0])
        require((endpoint["arm"],endpoint["step"],endpoint["owned_targets"])==
                (f"seed-{c['seed']}/{c['arm']}",32,118080),"Endpoint tag or optimizer cursor")
        scores={}
        for ref,embedded,raw in zip(articles,endpoint["articles"],raws[1:],strict=True):
            obj,total=parse_article(raw,ref,ref["ids"])
            require(embedded==obj,"Embedded and separately retained article differ")
            scores[ref["id"]]=total
        total=math.fsum(scores.values())
        require(endpoint["nll_sum"]==total and endpoint["mean_nll"]==total/118080
                and math.isclose(endpoint["perplexity"],math.exp(total/118080),rel_tol=4e-14),"Native endpoint")
        by_seed.setdefault(c["seed"],{})[c["arm"]]=scores
    return evaluate([r["master_seed"] for r in roster],by_seed,articles)


def synthetic():
    _,articles=reference()
    roster=audit()["rows"]
    cells=[];store={}
    def packed(obj):
        return json.dumps(obj,separators=(",",":"),sort_keys=True).encode()
    for i,r in enumerate(roster):
        seed=r["master_seed"]
        for arm in r["arm_order"]:
            path=f"seed-{seed}/{arm}/"
            sums=[];names=[];objs=[]
            for j,a in enumerate(articles):
                n=a["owned"]; flat=n*(8+(i-2)/1024*(arm==ARMS[1]))
                article=dict(article_id=a["id"],dev_ids_sha256=a["ids"],per_article=dict(documents=[
                    dict(id=a["id"],owned_targets=n,nll_sum=flat)],nll_precision="float64",
                    attention_execution="independent right-padded public causal rows",valid_tokens=n,
                    total_nll=flat,owned_key_sha256=a["keys"],mean_nll=flat/n))
                name=path+f"article-{j:02d}.json"
                store[name]=packed(article);sums.append(flat);objs.append(article)
                names.append(dict(id=a["id"],path=name,sha256=sha(store[name])))
            nid=path+"endpoint.json"
            total=math.fsum(sums)
            store[nid]=packed(dict(arm=path[:-1],step=32,owned_targets=118080,nll_sum=total,
                                   mean_nll=total/118080,perplexity=math.exp(total/118080),articles=objs))
            cells.append(dict(seed=seed,arm=arm,endpoint_path=nid,endpoint_sha256=sha(store[nid]),articles=names))
    result=after_closure(roster,cells,store.__getitem__)
    require(result["primary"]["differences_nats"]==[(i-2)/1024 for i in range(6)],"Synthetic paired truth")
    counts=[]
    def fail_if_read(_):
        counts.append(1)
        raise AssertionError("Opening science before final membership")
    def blocked(bad):
        try:
            after_closure(roster,bad,store.__getitem__,science=fail_if_read)
        except ValueError:
            pass
        else:
            raise AssertionError("Corrupt or partial fixture passed")
        require(not counts,"Scientific reader ran too soon")
    blocked(cells[:-1])
    store[cells[-1]["articles"][-1]["path"]]+=b" "
    blocked(cells)
    return "All 336 article sidecars and 12 complete endpoint checks passed; missing arm and corrupt final member blocked before science reader."

if __name__=="__main__":
    print(synthetic())
