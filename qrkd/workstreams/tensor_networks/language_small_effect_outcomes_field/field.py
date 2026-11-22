"""Analyze explicitly released native compacts; verify public closure before opening score vectors."""
from fractions import Fraction
from pathlib import Path
import argparse
import json
import math
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"language_small_effect_outcomes"))
import reduce as r
from operating import audit

LOCK = ("bdc97c222e5cacc06e1a60a1ffd88c8957ae5a0d:handoff/language-small-effect-v1/postlock/LOCK.json",
        "5d7be84b8ee54252e8aa93a4e19cfd79e05b283ea47daf91a3fca4028bf663f7")
GATE = ("9e8fc351a8486bf34ec8128c9bbadab4a0771972:research/protocols/W2-SMALL-R1-C-gate.json",
        "e03e937da67cce1c3771a989571d323e17b45c079ebca25d44da1c4f1bbb91af")
MASKED = "babad63894e94ddd769c3960c2cbf6006c71b6fa:research/evidence/language-wave/W2-SMALL-R1-P8-masked.json"
SAVED_OWNER26 = "e294def784c79ca283cd7a403d7d8a8ee053adbbdb4acb6668e00872886fd8dc"


def git_blob(ref, wanted=None):
    raw = subprocess.check_output(["git","show",ref],cwd=r.ROOT)
    if wanted is not None:
        r.require(r.sha(raw)==wanted,"Wrong original Git bytes: "+ref)
    return raw


def authority(roster, articles):
    lock = r.decode(git_blob(*LOCK))
    n = r.validate_lock(lock,roster)
    r.original_decision(lock)
    gate = r.decode(git_blob(*GATE))
    r.require(gate["status"]=="authorized" and gate["n"]==n==11
              and gate["decision_lock_sha256"]==lock["decision_sha256"] and
              gate["one_complete_cohort_before_effect_release"] is True,"C grant or count differs")
    proof = r.decode(git_blob(gate["decision_lock"],gate["decision_lock_sha256"]))
    blind = r.decode(git_blob(MASKED,gate["masked_pilot_receipt_sha256"]))
    review = r.decode(git_blob(gate["independent_source_review"],gate["independent_source_review_sha256"]))
    r.require(review["source_sha256"]==gate["source_sha256"] and
              gate["masked_receiver_source_sha256"]==review["masked_receiver_source_sha256"]==
              proof["masked_receiver_source_sha256"]==blind["source_sha256"],"R2 source chain changed")
    for name, digest in gate["source_sha256"].items():
        git_blob(review["producer_source"]+":workstreams/experiments/language_small_effect/"+name,digest)
    bind = r.decode(git_blob(gate["supervisor_binding"],gate["supervisor_binding_sha256"]))
    r.require(bind["confirmation_actor_sha256"]==gate["source_sha256"]["run_confirmation.py"] and
              bind["supervisor_sha256"]==gate["supervisor_sha256"],"Wrong R2 Job/actor binding")
    git_blob(gate["supervisor"],gate["supervisor_sha256"])
    keys, fixed = [], []
    def owners(entries):
        return r.sha(json.dumps(entries,separators=(",",":"),ensure_ascii=False).encode())
    for article in articles:
        part = [[article["id"],i] for i in range(1,article["owned"]+1)]
        r.require(owners(part)==article["keys"] and article["ids"]==r.OWNERS,
                  "Public article owner digest mismatch")
        keys.extend(part)
        if article["id"] not in r.EXCLUDE:
            fixed.extend(part)
    r.require((len(keys),len(fixed),owners(keys),owners(fixed)) ==
              (118080,115741,r.OWNERS,SAVED_OWNER26),"Reconstructed owner keys disagree")
    return n,blind,gate


def concordance(pack, refs, table):
    """Independent (all 28 and retained 26) raw numerator check, separate from reduce.panel."""
    summaries = {}
    for label, ex in (("primary_28",set()),("fixed_26",r.EXCLUDE)):
        rows, differences = [], []
        selected = [(j,ref) for j,ref in enumerate(refs) if ref["id"] not in ex]
        denom = sum(ref["owned"] for j,ref in selected)
        for pair in pack["pairs"]:
            c = pair["arms"][r.CAND]["article_nll_sums"]
            kd = pair["arms"][r.KD]["article_nll_sums"]
            dif = sum((Fraction.from_float(float(c[j]))-Fraction.from_float(float(kd[j]))
                       for j,ref in selected),Fraction())
            point = dif/denom
            rows.append({"seed":pair["master_seed"],"candidate_minus_kd_sum_nats":float(dif),
                         "numerator_ratio":[dif.numerator,dif.denominator],
                         "owned":denom,"candidate_minus_kd_per_target_nats":float(point)})
            differences.append(point)
        reported = table[label]
        r.require([float(x) for x in differences]==reported["seed_differences_nats"] and
                  float(statistics.mean(differences))==reported["mean_difference_nats"],
                  "Flat native numerator cross-check failed")
        per_article = {}
        for j,ref in selected:
            k=ref["id"]
            per_article[k] = sum((Fraction.from_float(float(p["arms"][r.CAND]["article_nll_sums"][j]))-
                Fraction.from_float(float(p["arms"][r.KD]["article_nll_sums"][j]))
                for p in pack["pairs"]),Fraction())/len(rows)
        avg_sum = sum(per_article.values(),Fraction())
        loo=table["article_omissions"]["from_"+str(len(selected))]
        for (j,ref),leave in zip(selected,loo,strict=True):
            r.require(leave["omitted"]==ref["id"] and float((avg_sum-per_article[ref["id"]])/
                      (denom-ref["owned"]))==leave["mean_difference_nats"],"Article removal differs")
        extrema=sorted(loo,key=lambda x:(x["mean_difference_nats"],x["omitted"]))
        summaries[label] = {"per_seed_flat_numerators":rows,"omissions_checked":len(loo),
            "most_negative_omission":[extrema[0]["omitted"],extrema[0]["mean_difference_nats"]],
            "most_positive_omission":[extrema[-1]["omitted"],extrema[-1]["mean_difference_nats"]],
            "negative_omission_means":sum(t["mean_difference_nats"]<0 for t in loo),
            "negative_seed_count":sum(d<0 for d in differences),
            "positive_seed_count":sum(d>0 for d in differences),
            "zero_seed_count":sum(d==0 for d in differences)}
    return summaries


def release_stage(release,n,gate):
    stage=release["stage"]
    r.require(stage in ("pilot","confirmation"),"Unregistered stage")
    # This public native status is direction-free. Verify every pair closed before any compact read.
    status=r.decode(git_blob(release["status_ref"],release["status_sha256"]))
    r.require(status["status"]=="complete","No partial stage analysis")
    if stage=="confirmation":
        r.require(status["locked_n"]==status["pairs_closed"]==n and status["arms_closed"]==2*n and
                  status["score_targets"]==n*2*118080 and status["source_sha256"]==gate["source_sha256"]
                  and status["gate_sha256"]==GATE[1],"Full R2 closure required")
        r.digest(status["cohort_commitment_sha256"])
    else:
        r.require(status["pairs_completed"]==len(status["pairs"])==8 and status["arms_completed"]==16
                  and status["development_targets_precharged"]==16*118080,"Full pilot closure required")
    pack=r.decode(git_blob(release["compact_ref"],release["compact_sha256"]))
    r.require(pack["lock_sha256"]==LOCK[1] and pack["source_status_sha256"]==[release["status_sha256"]],
              "Compact source status or lock differs")
    if stage=="confirmation":
        r.require(pack["closing_index_sha256"]==[status["cohort_commitment_sha256"]],"Closing index differs")
        actual_attempts=status["physical_attempts"]
    else:
        r.require([(p["seed"],p["seal_sha256"]) for p in status["pairs"]]==
                  [(p["master_seed"],p["seal_sha256"]) for p in pack["pairs"]],"Original pilot seals differ")
        actual_attempts=status["physical_attempts_precharged"]
    r.require(actual_attempts==sum(a["physical_attempts"] for p in pack["pairs"] for a in p["arms"].values()),
              "Physical operating ledger differs")
    return pack, status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release",type=Path,nargs="+")
    parser.add_argument("--reviewer-dir",type=Path,default=r.ROOT/"workstreams/reviewer/language_small_effect")
    args=parser.parse_args()
    roster,articles=r.public()
    count,blind,gate=authority(roster,articles)
    packs=[]
    output={"lock_sha256":LOCK[1],"positive_gate_sha256":GATE[1],"original_count":count,
            "owner_sha256":{"28":r.OWNERS,"26":SAVED_OWNER26},"confirm_runner_r2":gate["source_sha256"],
            "source_compactor":"89e5fe1f985b2e5917216b2a7e6ca1f6a3387e3d","stages":{}}
    for source in args.release:
        release=r.decode(source.read_bytes())
        stage=release["stage"]
        r.require(stage not in output["stages"],"Repeated stage")
        pack,status=release_stage(release,count,gate)
        native=audit(release,pack,status,lambda ref,h:r.decode(git_blob(ref,h)),r.require)
        r.validate_pack(pack,stage,roster,articles,count)
        calc=r.reviewer_inference(args.reviewer_dir) if stage=="confirmation" else None
        table=r.reduce_stage(pack,articles,calc)
        separate=concordance(pack,articles,table)
        if stage=="pilot":
            vals=[Fraction(*v["numerator_ratio"])/v["owned"] for v in separate["primary_28"]["per_seed_flat_numerators"]]
            sd=math.sqrt(float(statistics.variance(vals)))
            r.require(sd==blind["sample_sd_nats"],"Masked pilot SD differs from signed paired observations")
            separate["registered_blind_sd_reconstructed"]=sd
        output["stages"][stage]={"return":release,"per_seed_and_article_table":table,
                                 "crosscheck":separate,"native_operating":native}
        packs.append(pack)
    output["operational_totals"]=r.resource_ledger(packs)
    sys.stdout.buffer.write((json.dumps(output,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    main()
