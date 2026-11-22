"""Recompute the pilot, state overlaps, full input derivatives, timings and rank checks."""
import argparse
import hashlib
import io
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
import re
import statistics
import subprocess

import numpy as np
from scipy.stats import spearmanr


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(ref, name):
    return subprocess.check_output(["git", "show", f"{ref}:{name}"])


def jsn(ref, name):
    return json.loads(git(ref, name))


def pilot():
    pack = jsn("a5b959a64123d3cccdf5e2bd74ed76523183980c", "handoff/language-small-effect-v1/peer/audit/postlock-pilot/pilot-pack.json")
    roster = jsn("139f918c2803b6510c646f822b76e91fe64e1165","workstreams/tensor_networks/language_small_effect_roster/roster.json")
    pairs = []
    for pair, reg in zip(pack["pairs"], roster["pilot"], strict=True):
        assert reg["master_seed"] == pair["master_seed"] and pair["arm_order"] == reg["arm_order"]
        totals = {}
        for arm, rec in pair["arms"].items():
            assert rec["physical_attempts"] == 127 and rec["physical_training_target_presentations"] == 32976
            values = rec["article_nll_sums"]
            assert len(values) == 28
            totals[arm] = sum(map(Fraction,values)) / 118080
        pairs.append([reg["master_seed"],float(totals["row_l2_sparse_r1"] - totals["ordinary_kd"])])
    return {"paired_master_seeds_and_deltas": pairs,"mean": statistics.mean(v for _,v in pairs), "lower":sum(v<0 for _,v in pairs),"targets_per_arm":[32976,118080],"steps_per_arm":127}


def timings(raw):
    cpu = {}
    for name in ["32-analytic-f2-64.json", "33-mps-f2-64.json"]:
        b=(raw/"cells"/name).read_bytes()
        r=json.loads(b)["observation"]
        assert r["n"] == 64 and r["mode"] == "f2" and r["affinity"] == [1] and r["torch_threads"] == 1
        blocks = r["warm"]
        assert list(map(len, blocks)) == [3]*5
        ms=1e3*statistics.median(statistics.median(s["combined_s"] for s in batch) for batch in blocks)
        cpu[r["method"]]={"file_sha256":sha(b),"median_ms":ms,"cpu":r["cpu_model"], "metadata":r["metadata"]}
    g=jsn("1ee1a9385fd3daf1813c3b700f453eaff6be00d9","handoff/language-efficiency-v1/profile/peer/result.json")
    modes={}
    for mode in g["median_measured_fraction"]:
        rows=[x for x in g["steps"] if x["phase"]=="measured" and x["mode"]==mode]
        assert len(rows)==3 and all(sum(x["mask"]["owned_per_row"])==319 for x in rows)
        frac=statistics.median(x["relation_wall_s"]/x["whole_step"]["wall_s"] for x in rows)
        assert math.isclose(frac,g["median_measured_fraction"][mode], abs_tol=3e-15)
        modes[mode]={"median_within_step_percent":100*frac,"whole_step_median_ms":1e3*statistics.median(x["whole_step"]["wall_s"] for x in rows)}
    return {"warm_cpu":cpu,"exact_mps_over_specialized":cpu["mps"]["median_ms"]/cpu["analytic"]["median_ms"],"4070_laptop_profile":modes}


def wire_state(a, b=None, entangle=True):
    # Physical wire 0 is the lowest address bit. Enumerate each output amplitude directly.
    bits=np.array([[(i>>q)&1 for q in range(4)] for i in range(16)])
    inputs=bits.copy()
    if entangle:
        for q in [2,1,0]:
            inputs[:,q+1]^=inputs[:,q]
    weights=np.prod(np.where(inputs,np.sin(a/2),np.cos(a/2)),axis=1)
    if b is None:
        return weights
    return weights*np.exp(1j*((bits-.5)@b))


def screen():
    key="workstreams/classical_baselines/language_noncommuting_reupload/measurement/"
    ref="ff06db3ad9bb5994bfe66a9f77de1c934eca7821"
    d=jsn(ref,key+"result.json")
    grad=np.load(io.BytesIO(git(ref,key+"raw-gradients-fp64.npz")),allow_pickle=False)
    rankings=[]; angles=[]; discrepancy={"student":[],"teacher":[]}; rank_preserved=[]; all_errors=[]
    for cell in d["windows"]:
        for role in discrepancy:
            xa,xb=(np.array(cell["reconstructed_wire_angles"][role][k]) for k in ["a","b"])
            values={}
            for name,use in [("candidate",True),("no_cnot",False),("original",True)]:
                states=[wire_state(a+b if name=="original" else a,None if name=="original" else b,use) for a,b in zip(xa,xb)]
                values[name]=np.array([abs(np.vdot(states[i],states[j]))**2 for i,j in itertools.combinations(range(4),2)])
                all_errors.append(float(max(abs(values[name]-cell["fp64_full_pair_values"][role][name]))))
            discrepancy[role].extend(abs(values["candidate"]-values["no_cnot"]))
            if role=="teacher":
                rank_preserved.append(bool(np.array_equal(np.argsort(values["candidate"]),np.argsort(values["no_cnot"]))))
                rankings.append({name:float(spearmanr(1-vals,cell["teacher_js_nats"]).statistic) for name,vals in values.items()})
        prefix=f'batch{cell["batch_index"]:03d}-'
        u,v=(grad[prefix+x+"-weighted-vjp"].ravel() for x in ["candidate","original"])
        angles.append(1-float(u@v/(np.linalg.norm(u)*np.linalg.norm(v))))
    assert max(all_errors)<2e-14 and all(rank_preserved)
    return {"score_max_abs_vs_stored":max(all_errors),"per_window_spearman":rankings,"mean_spearman":{k:statistics.mean(x[k] for x in rankings) for k in rankings[0]},"strict_wins":sum(x["candidate"]>x["original"] for x in rankings),"per_role_changed_max_abs":{k:[sum(vv>1e-12 for vv in v).item(),max(v)] for k,v in discrepancy.items()},"median_gradient_one_minus_cos":statistics.median(angles),"unchanged_teacher_rank_vectors":sum(rank_preserved)}


def browser(html):
    from bs4 import BeautifulSoup
    html_bytes=html.read_bytes(); dom=BeautifulSoup(html_bytes,"html.parser")
    data=dom.select_one("#rows").string
    engine=dom.select_one("#engine").string + dom.find_all("script")[-1].string
    original=git("a69940bce95e3c8dee7cd549c56710431d875689","handoff/language-minilm-v1/peer/fit-only-alternative/selected-native-rows/selected-native-rows.npz")
    source=np.load(io.BytesIO(original),allow_pickle=False)["fit-010-student"][:2].astype(float)
    assert np.array_equal(np.array(json.loads(data)),source)
    # Execute the literal offline JavaScript engine against a minimal DOM and compare both switch positions.
    stub='const fields=new Map();const document={getElementById(id){if(!fields.has(id))fields.set(id,{textContent:id==="rows"?'+json.dumps(data)+':"",checked:true,addEventListener(){}});return fields.get(id)}};'
    js=stub+engine+"\nconsole.log(JSON.stringify({on:compare(rows,true),off:compare(rows,false),visible:[el('dense').value,el('exact').value,el('error').value,el('verdict').textContent]}));"
    results=json.loads(subprocess.run(["node","-"],input=js,text=True,encoding="utf-8",capture_output=True,check=True).stdout)
    # Holomorphic extension for RY tensor product with a common real permutation. The row length uses x*x for positive real norm.
    def score(x,entangle):
        pooled=x.reshape(2,32,12).mean(axis=2)
        unit=pooled/np.sqrt(np.sum(pooled*pooled,axis=1,keepdims=True))
        a=unit.reshape(2,8,4).sum(axis=1)
        states=[wire_state(t,entangle=entangle) for t in a]
        return np.dot(*states)**2
    known={}
    for name,chain in [("on",True),("off",False)]:
        ref=score(source,chain)
        deriv=[]
        for i in range(source.size):
            x=source.astype(complex); x.flat[i]+=1j*1e-25
            deriv.append(score(x,chain).imag/1e-25)
        v=results[name]; gd=np.array(v["gd"]).ravel(); ge=np.array(v["ge"]).ravel()
        assert len(gd)==len(ge)==768
        a=max(abs(gd-deriv)); b=max(abs(ge-deriv))
        assert max(a,b,abs(v["dense"]-ref),abs(v["exact"]-ref))<1e-12
        known[name]={"independent_score":ref,"browser_dense":v["dense"],"browser_exact":v["exact"],"coordinates":len(gd),"maximum_abs_dense_vs_independent":a,"maximum_abs_formula_vs_independent":b,"largest_browser_dense_formula_difference":max(abs(gd-ge))}
    return {"html_sha256":sha(html_bytes),"source_npz_sha256":sha(original),"javascript_display":results["visible"],"both_switches":known}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("html",type=Path);p.add_argument("tn004",type=Path);p.add_argument("output",type=Path)
    o=p.parse_args()
    out={"reviewer_id":"01a20188-c71a-7c51-9938-ddccdca93cd0","pilot":pilot(),"timing":timings(o.tn004),"ycz":screen(),"offline":browser(o.html)}
    o.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
