"""Reconstruct validation-only eligibility and amortization on a named 64-pair workload."""
import math
import statistics

from common import *


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(r):
    values=[]
    for role in ROLES:
        d=r[role]
        values.extend((d["value_rmse"]/.02,d["raw_gradient"]["relative"]/.1,(1-d["raw_gradient"]["cosine"])/.05))
    u=r["update"]["both"]
    return max(*values,u["relative"]/.1,(1-u["cosine"])/.05)


def decision(out):
    results={};inputs={}
    for name in BANKS:
        for target in TARGETS:
            paths=sorted((out/"validation").glob(f"{name}-{target}-*.json"))
            assert len(paths)==2
            cells=[read(p) for p in paths]
            inputs.update({str(p.relative_to(out)).replace("\\","/"):sha256(p) for p in paths})
            rows=[]
            for kind in FITTED:
                for stage in STAGES:
                    uid=kind+"-"+stage
                    scores=[ratio(c["records"][uid]) for c in cells]
                    rows.append(dict(id=uid,kind=kind,stage=stage,scores=scores,worst=max(scores),pass_all=max(scores)<=1))
            rows.sort(key=lambda r:(r["worst"],r["kind"],STAGES.index(r["stage"])))
            selected=next((r["id"] for r in rows if r["pass_all"]),None)
            results[name+"/"+target]=dict(chosen=selected,all_passing=[v["id"] for v in rows if v["pass_all"]],
                                          smallest_error_diagnostic=rows[0]["id"],candidates=rows)
    return dict(protocol="SUR-001-D1",inputs=inputs,results=results)


def break_even(fixed,delta):
    # Difference (candidate minus exact) equals fixed + (uses-1)*delta.
    if fixed<=0 and delta<=0:
        return 1
    if delta>=0:
        return None
    return 1+int(math.ceil(max(fixed,0.)/(-delta)))


def frontier(out):
    result={}
    for name in BANKS:
        for target in TARGETS:
            val=sorted((out/"validation").glob(f"{name}-{target}-*.json"))
            batches=[read(p) for p in val]
            cell=max(batches,key=lambda z:z["step"])
            receipts={r:read(fit_path(out,name,target,r)/"receipt.json") for r in ROLES}
            registry_cost=sum(z["wall_seconds"] for z in batches)+sum(v["fit_wall_seconds"] for v in receipts.values())
            table={}
            records=cell["records"]
            for uid,r in records.items():
                if r["kind"] not in FITTED:
                    continue
                def fitcost(role):
                    stages=STAGES if r["stage"]=="refresh" else ("base",)
                    return sum(receipts[role]["stages"][s]["methods"][r["kind"]]["standalone_new_cost_s"] for s in stages)
                for route in ("both","teacher_only","student_only"):
                    use_t=route!="student_only";use_s=route!="teacher_only"
                    fit=(fitcost("teacher") if use_t else 0)+(fitcost("student") if use_s else 0)
                    for cache in (False,True):
                        teacher="teacher_materialize";student="live_student_vjp"
                        exacts=[records[s+"-base"] for s in ("DIRECT","STRUCT")]
                        # A fixed cache lookup operation is shared by the modeled alternatives;
                        # do not turn jitter of an equivalent dict/digest lookup into a gain.
                        hit=statistics.median(v["timing"]["cache_lookup"]["warm_s"] for v in records.values())
                        et=min(exacts,key=lambda v:v["timing"][teacher]["cold_s" if cache else "warm_s"])
                        es=min(exacts,key=lambda v:v["timing"][student]["warm_s"])
                        tt=r if use_t else et
                        ss=r if use_s else es
                        def cost(t,s):
                            ct=t["timing"][teacher];cs=s["timing"][student]
                            # Include loading the chosen weights and validating the cached target identity.
                            initial=ct["cold_s"]+cs["cold_s"]+t["load_role_seconds"]["teacher"]+s["load_role_seconds"]["student"]+(hit if cache else 0)
                            steady=cs["warm_s"]+(hit if cache else ct["warm_s"])
                            return initial,steady
                        i0,v0=cost(et,es);i1,v1=cost(tt,ss)
                        key=uid+"/"+route+("/cached" if cache else "/fresh")
                        vals={}
                        for uses in (1,10,100,1000):
                            vals[uses]=dict(exact_s=i0+(uses-1)*v0,candidate_fit_only_s=fit+i1+(uses-1)*v1,
                                            candidate_full_search_s=registry_cost+i1+(uses-1)*v1)
                        table[key]=dict(exact_teacher=et["kind"],exact_student=es["kind"],marginal_exact_s=v0,
                                        marginal_candidate_s=v1,cold_candidate_fit_s=fit,cold_search_s=registry_cost,
                                        break_even_fit_uses=break_even(fit+i1-i0,v1-v0),
                                        break_even_full_search_uses=break_even(registry_cost+i1-i0,v1-v0),
                                        costs=vals)
            result[name+"/"+target]=table
    return result
