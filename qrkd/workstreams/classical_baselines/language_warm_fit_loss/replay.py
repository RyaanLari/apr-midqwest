"""Recompute warm same-B4 fitting CE and KD components without reading scores."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[3]
FREEZE="d4d8267acc377626aaa64fc5d0f7dda4c5973525"
WARM="ad1ea402164e3f173fa5996db9108fa203407b22"
BROKEN="f3d3c867ca65bbd58615af3cd5eae2002fe760aa"
WITNESS="090a4b3b51a7890a606375bcce0f3984be5d40ef:workstreams/tensor_networks/language_warm_suffix/full-suffix.json"
OWNERS_AUDIT="3d889080a18236fee074a1dc32aa6c1b16395683:workstreams/classical_baselines/language_warm_review/preflight.json"
OLD_WITNESS="7839af07867257722d69a0bb07abafa159f1dc44:handoff/language-pair-coverage-v1/gmatch/runner/training-witness.json"
PEER="handoff/language-minilm-v1/peer/"
PREFIX="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
SUFFIX="cd667c739ca09a9766e33b3a926a05ac6d65dd4a4fe11607f07fc43198042a4b"
CHECKPOINT="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
RESTORE="01558f3b1836f3c0583daf8c459010346946fcdda529b3d9664273675c4d3ef4"
ARMS={"ordinary":"warm_ordinary_kd","intact":"warm_sparse_r1_lambda4","broken":"warm_sparse_r1_permuted"}
INTERVALS=(("full",128,254),("128–159",128,159),("160–191",160,191),("192–223",192,223),("224–254",224,254))
CONTRASTS=(("intact","ordinary"),("broken","intact"),("broken","ordinary"))
METRICS=("gold_task_ce_per_owned","T_squared_KL_per_owned","native_base_per_owned")
FILES={}


def sha(b):
    return sha256(b).hexdigest()


def digest(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode())


def record(ref,b):
    FILES[ref]={"sha256":sha(b),"bytes":len(b)}
    return b


def blob(ref):
    return record(ref,subprocess.check_output(["git","show",ref],cwd=ROOT))


class Archive:
    def __init__(self,ref,slug,root,sha_zip):
        self.location=f"{ref}:{PEER}{slug}/"
        self.index=json.loads(blob(self.location+"NATIVE-FILES.json"))
        raw=blob(self.location+"native-analysis.zip")
        assert self.index["zip_sha256"]==sha_zip==sha(raw) and self.index["zip_bytes"]==len(raw)
        self.archive=ZipFile(BytesIO(raw))
        self.root=root+"/"

    def fit_member(self,name):
        permitted={"identity.json","budget.jsonl","assignment-plan.json"}
        assert name in permitted or name.endswith(("/fit-attempts.jsonl","/restore.json")),name
        actual=self.root+name
        b=record(self.location+"native-analysis.zip!"+actual,self.archive.read(actual))
        assert FILES[self.location+"native-analysis.zip!"+actual]==self.index["members"][actual]
        return b

    def json(self,name):
        return json.loads(self.fit_member(name))

    def jsonl(self,name):
        return [json.loads(b) for b in self.fit_member(name).splitlines()]


@lru_cache(maxsize=1)
def tape():
    raw=blob(WITNESS)
    assert sha(raw)=="19bc3634447b228ada8a3068d0274d42aa00b6aa7a959e4439082f542dc33458"
    d=json.loads(raw)
    audit=json.loads(blob(OWNERS_AUDIT))["fit_roster"]
    old=json.loads(blob(OLD_WITNESS))
    assert d["prefix_sha256"]==old["native_tape_sha256"]==PREFIX and d["suffix_sha256"]==SUFFIX
    assert d["native_source"]==old["native_commit"] and d["seed"]==old["approved_seed"]==209837
    assert len(old["steps"])==127 and sum(s["owned_targets"] for s in old["steps"])==32976
    assert d["prefix_owned"]==audit["owned_prefix"]==old["total_owned_fit_targets"]==32976
    assert d["whole_owned"]==audit["owned_full"]==65755 and d["all_254_sha256"]==audit["tape_full"]
    assert len(d["rows"])==127
    owner=[]
    roster=[]
    documents=set()
    for r in d["rows"]:
        ws=r["four_B1_rows"]
        assert len(ws)==4 and all(w["epoch"]==0 and w["document_id"].startswith("wikitext2:train:") for w in ws)
        b=[{k:v for k,v in w.items() if k!="owned"} for w in ws]
        roster.append(b)
        assert digest(b)==r["batch_sha256"]
        local=[]
        for w in ws:
            documents.add(w["document_id"])
            assert w["owned"]==w["end"]-w["first_owned"] and w["first_owned"]>w["start"]
            local.extend((w["epoch"],w["document_id"],k) for k in range(w["first_owned"],w["end"]))
        assert len(local)==r["owned_targets"]
        owner.extend(local)
    assert digest(roster)==SUFFIX and digest(owner)==d["suffix_owner_keys_sha256"]
    assert len(owner)==len(set(owner))==d["suffix_owned"]==32779
    assert roster[0]==audit["first_batch"]
    first=roster[0][0]
    # Epoch-zero scheduler emits this article's owned intervals in order with no holes.
    # A first resumed B1 starting mid-article therefore includes a known prefix-owned context.
    context=list(range(first["start"],first["first_owned"]))
    assert len(context)==64 and context[0]==1472 and context[-1]==1535
    overlap=dict(prefix_owned_targets=d["prefix_owned"],suffix_owned_targets=d["suffix_owned"],
                 full_254_owned_unique=d["whole_owned"],overlapping_owned_keys=d["prefix_owned"]+d["suffix_owned"]-d["whole_owned"],
                 owner_key="epoch, article ID, next-token offset",
                 source_full_owner_audited_by=OWNERS_AUDIT,suffix_context_locations_in_prior_prefix_at_first_B1=len(context),
                 first_context_article=first["document_id"],prior_context_offsets_inclusive=[context[0],context[-1]],
                 repeated_article_or_lexical_context_rule="These are new owned positions, with overlapping host context and possible repeated token IDs.",
                 lexical_token_identity_overlap_measured=False,distinct_suffix_articles=len(documents))
    return {r["step"]:r for r in d["rows"]},overlap


def match_precharges(journal,charges,arm,roster):
    wanted=[r for r in charges if r["event"]=="update_attempt" and r["arm"]==arm]
    assert len(wanted)==len(journal) and len({x["global_attempt"] for x in wanted})==len(wanted)
    cursor=127
    attempts=[]
    scientific=[]
    for i,(r,c) in enumerate(zip(journal,wanted,strict=True),1):
        law=roster[cursor+1]
        assert r["physical_attempt_arm"]==i and c["global_attempt"]==r["charged_global_attempt"]
        assert r["logical_step"]==c["logical_step"]==law["step"]==cursor+1
        assert r["owned_targets"]==c["expected_owned_targets"]==law["owned_targets"]==r["values"]["valid_targets"]
        assert r["batch_sha256"]==law["batch_sha256"]
        o=r["observation"]
        applied=o["outcome"]=="applied"
        assert o["adam_step_before"]==cursor and o["adam_step_after"]==cursor+int(applied)
        assert r["values"]["optimizer_applied"]==applied and o["optimizer_step_calls"]==int(applied)
        if applied:
            cursor+=1
            scientific.append(r)
        else:
            assert o["outcome"]=="amp_skip" and o["rng_restored_after_skip"]
        attempts.append(dict(step=r["logical_step"],physical_attempt=i,global_precharge=r["charged_global_attempt"],
                             applied=applied,owned=r["owned_targets"],retry=i>1 and r["logical_step"]==journal[i-2]["logical_step"]))
    assert cursor==254 and [r["logical_step"] for r in scientific]==list(range(128,255))
    summary=dict(precharges=len(wanted),journaled_attempts=len(journal),applied_updates=len(scientific),
                 nonapplied_attempts=len(journal)-len(scientific),same_cursor_retry_attempts=sum(r["retry"] for r in attempts),
                 physical_target_presentations=sum(r["owned"] for r in attempts))
    return scientific,attempts,summary


def compact(rec,role,law,assignment):
    a=rec["values"]
    n,step=a["valid_targets"],rec["logical_step"]
    g=float(a["task_ce_sum"]); k=float(a["kd_sum"])
    assert math.isfinite(g) and math.isfinite(k) and g>=0 and k>=0
    r=a["relation"]
    pairs=[]
    raw=None
    donor=None
    plan_members=[]
    if role=="ordinary":
        assert r is None
    else:
        assert len(r["keys"])>=1
        core={k:r[k] for k in ("keys","pairs","triples")}
        assert digest(core)==law["relation_sha256"] and r["pairs"]==law["ordered_valid_pair_indices"]
        pairs=[tuple(p) for p in r["pairs"]]
        assert len(pairs)==law["pair_occurrences"]
        if pairs:
            assert set(r["raw_losses"])=={"relation"}
            raw=r["raw_losses"]["relation"]
            assert math.isfinite(raw) and raw>=0
            for i,j in pairs:
                keys=r["keys"]
                plan_members.append(tuple((keys[o]["sample_id"],keys[o]["document_id"],keys[o]["offset"],keys[o]["token_id"]) for o in (i,j)))
        else:
            assert step==164 and len(r["keys"])==1 and not r["raw_losses"]
        if role=="broken":
            x=r["target_control"]
            donor=x["donor_step"]
            assert x["step"]==step and x["native_live_aligned_matches_capture"] and donor==assignment["donor_step"]
            assert assignment["batch_sha256"]==rec["batch_sha256"] and assignment["relation_sha256"]==law["relation_sha256"]
            assert (not pairs and donor is None) or (pairs and donor!=step and donor is not None)
            assert len(x["aligned_sha256"])==len(x["displaced_sha256"])==64
    weighted=.5*(g+k)/n
    extra=0. if raw is None else 4*raw
    err=abs(weighted+extra-a["objective"])
    assert err<=2e-6
    v={METRICS[0]:g/n,METRICS[1]:k/n,METRICS[2]:weighted,"unscaled_teacher_KL_per_owned":k/(4*n)}
    return dict(step=step,batch_sha256=rec["batch_sha256"],owned=n,task_ce_sum=g,kd_sum=k,
                measured_per_owned=v,raw_auxiliary_mean_huber=raw,coefficient_times_auxiliary=extra,
                ordered_auxiliary_occurrences=len(pairs),unique_within_step_semantic_pairs=len(set(plan_members)),
                semantic_pair_occurrence_keys=plan_members,auxiliary_donor_step=donor,native_objective=a["objective"],
                reconstruction_abs=err)


def attach():
    roster,overlap=tape()
    ordinary=Archive(WARM,"w2-warm-r1-suffix","W2-WARM-R1-SUFFIX",
        "783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225")
    late=Archive(BROKEN,"w2-warm-perm-r1","W2-WARM-PERM-R1","4bcc8f8f08f332718faf3dd1656ffeeb6c98897001d032d634817326f2e1414d")
    ids={a:z.json("identity.json") for a,z in (("paired",ordinary),("permutation",late))}
    assert {x["source_checkpoint_sha256"] for x in ids.values()}=={CHECKPOINT}
    assert ids["paired"]["prefix_sha256"]==PREFIX
    assert ids["paired"]["suffix_sha256"]==ids["permutation"]["suffix_tape_sha256"]==SUFFIX
    for key in ("seed","teacher_tensor_sha256","device"):
        assert ids["paired"][key]==ids["permutation"][key]
    assert ids["paired"]["seed"]==209837 and ids["permutation"]["required_warm_restore_sha256"]==RESTORE
    assert ids["paired"]["device"]["fingerprint_sha256"]=="e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"
    ass=late.json("assignment-plan.json")
    assert ass["plan_sha256"]==ids["permutation"]["assignment_sha256"] and ass["tape_sha256"]==SUFFIX
    assign={x["step"]:x for x in ass["rows"]}
    actual_donors=[x["donor_step"] for x in assign.values() if x["pair_occurrences"]>0]
    assert len(set(actual_donors))==len(actual_donors)==126
    assert set(actual_donors)=={r["step"] for r in roster.values() if r["pair_occurrences"]>0}
    rows={}; attempts={}; attempts_info={}; restores=[]
    for role,z in (("ordinary",ordinary),("intact",ordinary),("broken",late)):
        name=ARMS[role]
        restored=z.json(name+"/restore.json")
        assert restored["restore_sha256"]==RESTORE and restored["source_checkpoint_sha256"]==CHECKPOINT
        assert restored["source_owned_targets"]==32976 and restored["source_step"]==127
        restores.append(restored)
        complete,trace,acc=match_precharges(z.jsonl(name+"/fit-attempts.jsonl"),z.jsonl("budget.jsonl"),name,roster)
        steps=[compact(r,role,roster[r["logical_step"]],assign[r["logical_step"]]) for r in complete]
        rows[role]=steps
        attempts[role]=trace
        attempts_info[role]=acc
    assert all(m==restores[0] for m in restores)
    assert len({tuple((r["step"],r["batch_sha256"],r["owned"]) for r in arm) for arm in rows.values()})==1
    return rows,attempts,attempts_info,overlap


def summary(rr):
    n=sum(x["owned"] for x in rr)
    a=math.fsum(x["task_ce_sum"] for x in rr)
    b=math.fsum(x["kd_sum"] for x in rr)
    aux=[x["raw_auxiliary_mean_huber"] for x in rr if x["raw_auxiliary_mean_huber"] is not None]
    all_pairs=[p for x in rr for p in x["semantic_pair_occurrence_keys"]]
    return dict(step_count=len(rr),owned=n,ce_sum=a,kd_sum=b,
                preupdate={METRICS[0]:a/n,METRICS[1]:b/n,METRICS[2]:.5*(a+b)/n,"unscaled_teacher_KL_per_owned":b/(4*n)},
                aux_active_steps=len(aux),aux_empty_graph_steps=[x["step"] for x in rr if x["step"]==164],
                ordered_aux_occurrences=len(all_pairs),within_step_unique_aux_pairs=sum(x["unique_within_step_semantic_pairs"] for x in rr),
                globally_unique_semantic_aux_pairs=len(set(all_pairs)),
                mean_raw_huber_over_active_steps=statistics.mean(aux) if aux else None,
                objective_reconstruction_max_abs=max(x["reconstruction_abs"] for x in rr))


def contrast(left,right):
    # Pair by step and same denominator before subtracting. Native base = half each source component.
    pc=[];pk=[];step=[]
    for a,b in zip(left,right,strict=True):
        assert (a["step"],a["owned"],a["batch_sha256"])==(b["step"],b["owned"],b["batch_sha256"])
        ce=a["task_ce_sum"]-b["task_ce_sum"]
        kd=a["kd_sum"]-b["kd_sum"]
        n=a["owned"]
        pc.append(ce);pk.append(kd)
        base=.5*(ce+kd)
        signs=["higher" if d>0 else "lower" if d<0 else "equal" for d in (ce,kd,base)]
        step.append(dict(step=a["step"],valid_targets=n,delta_owned={METRICS[0]:ce/n,METRICS[1]:kd/n,METRICS[2]:base/n},
                         delta_signs=dict(zip(METRICS,signs,strict=True))))
    n=sum(x["owned"] for x in left)
    ce=math.fsum(pc)/n; kd=math.fsum(pk)/n
    counts={m:{s:sum(x["delta_signs"][m]==s for x in step) for s in ("higher","lower","equal")} for m in METRICS}
    return dict(total_steps=len(step),owned=n,token_weighted_delta={METRICS[0]:ce,METRICS[1]:kd,METRICS[2]:.5*(ce+kd),
                       "unscaled_teacher_KL_per_owned":kd/4},half_weight_contributions_to_base_delta={"CE":.5*ce,"KD":.5*kd},
                per_step_sign_counts=counts),step


def analyze():
    rows,attempts,accounting,overlap=attach()
    intervals={}
    full_steps={}
    for key,start,end in INTERVALS:
        windows={a:[r for r in rs if start<=r["step"]<=end] for a,rs in rows.items()}
        seas={a:summary(v) for a,v in windows.items()}
        paired={}
        for left,right in CONTRASTS:
            name=f"{left}_minus_{right}"
            paired[name],perstep=contrast(windows[left],windows[right])
            if key=="full":
                full_steps[name]=perstep
        intervals[key]=dict(first_step=start,last_step=end,arms=seas,contrasts=paired)
    first={a:rows[a][0] for a in rows}
    a,b,c=(first[k] for k in ("ordinary","intact","broken"))
    exact=all(p["task_ce_sum"]==a["task_ce_sum"] and p["kd_sum"]==a["kd_sum"] for p in (b,c))
    discrepancies={name:{m:p["measured_per_owned"][m]-a["measured_per_owned"][m] for m in METRICS} for name,p in first.items()}
    report=dict(protocol=FREEZE,immutable_input_files=FILES,ownership=overlap,
                common_first_B4=dict(step=128,owned=a["owned"],batch_sha256=a["batch_sha256"],source_restore_sha256=RESTORE,
                    exactly_equal_gold_ce_and_scaled_kd=exact,metrics={n:s["measured_per_owned"] for n,s in first.items()},
                    deltas_vs_ordinary=discrepancies),
                empty_164_all_arms={n:rs[164-128] for n,rs in rows.items()},physical_accounting=accounting,
                intervals=intervals,stepwise_contrasts=full_steps,
                physical_nonapplied_or_retry={k:[x for x in v if not x["applied"] or x["retry"]] for k,v in attempts.items()},
                local_model_calls=0,local_optimizer_steps=0,local_cuda_calls=0,development_scores_read=0)
    assert all(a["owned"]==32779 for a in intervals["full"]["arms"].values())
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    opts=p.parse_args()
    a=analyze()
    with opts.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(a,indent=2,allow_nan=False)+"\n")
    print(json.dumps(a["intervals"]["full"]["contrasts"],indent=2))
