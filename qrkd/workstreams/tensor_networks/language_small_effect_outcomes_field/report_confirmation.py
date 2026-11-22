"""Render the reviewed decision and the retained full-cohort tables for presentation."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def write_report(raw):
    data=json.loads(raw)
    p=data["paired_comparison"]
    t=p["per_seed_and_article_table"]
    inf=t["registered_confirmation"]
    if (t["stage"],inf["n"],data["verified_native_article_members"])!=("confirmation",11,616):
        raise ValueError("A completely authenticated 11-pair table is required")
    delta=inf["paired_mean"]; lo,hi=inf["ci95"]
    labels={"supports_benefit_at_least_benchmark":"supports a benefit at least this large",
            "excludes_benefit_at_least_benchmark":"excludes a benefit this large",
            "inconclusive_at_benchmark":"does not resolve a benefit this large"}
    if inf["any_harm_supported"]:
        sign="The interval is entirely above zero, favoring ordinary KD."
    elif inf["any_improvement_supported"]:
        sign="The interval is entirely below zero, favoring the candidate."
    else:
        sign="The interval includes zero."
    lines=["# WikiText-2 confirmation across 11 paired student seeds","",
        f"The row-L2/R1 candidate changed mean NLL by **{delta:+.9f} nats per target** relative to ordinary KD (95% paired t interval **[{lo:+.9f}, {hi:+.9f}]**). {sign} Lower NLL favors the candidate. Each seed contributes one difference over the same 118,080 owned prediction targets on 28 articles.","",
        f"The between-seed SD was {inf['sample_sd']:.9f} nats and the SE was {inf['se']:.9f}. The interval half-width was {inf['ci_half_width']:.9f}. The candidate had lower NLL in {inf['seed_pairs_lower']} pairs, higher NLL in {inf['seed_pairs_higher']} and an exact tie in {inf['seed_pairs_exact_tie']}.","",
        "| Registered magnitude | Decision from the primary interval |","|---|---|"]
    for label,key in (("Original paper, 0.001329244 nats","original_M"),
                      ("Revised paper context, 0.002967665 nats","revision_context"),
                      ("Standing practical threshold, 0.020000000 nats","existing_002")):
        lines.append(f"| {label} | {labels[inf['one_interval_claims'][key]]} |")
    lines+=["",f"The paired geometric PPL ratio (candidate/KD) was {inf['geometric_mean_paired_ppl_ratio']:.9f}, equivalent to {p['presentation']['paired_mean_ppl_percentage']:+.5f}%.","",
        "| Article set | Owned targets per student | Ordinary KD NLL | Candidate NLL | Difference | Geometric seed PPL, KD / candidate |",
        "|---|---:|---:|---:|---:|---:|"]
    for k,name in (("primary_28","All 28"),("fixed_26","Fixed 26")):
        v=t[k];kd=v["arms"]["ordinary_kd"];candidate=v["arms"]["row_l2_sparse_r1"]
        lines.append(f"| {name} | {v['owned_targets']:,} | {kd['mean_seed_nll']:.9f} | {candidate['mean_seed_nll']:.9f} | {v['mean_difference_nats']:+.9f} | {kd['ppl_from_mean_seed_nll']:.3f} / {candidate['ppl_from_mean_seed_nll']:.3f} |")
    lines+=[""]
    for k,title in (("primary_28","28"),("fixed_26","fixed 26")):
        s=p["crosscheck"][k];mi=s["most_negative_omission"];ma=s["most_positive_omission"]
        lines.append(f"Omitting each article in turn from the {title} gave means from {mi[1]:+.9f} ({mi[0]}) to {ma[1]:+.9f} ({ma[0]}).")
    first,second=data["charged_process_wall_s"];a,b=data["physical_updates_by_job"]
    lines+=["","## Compute and scope","",
        f"The first Job used {first:.3f} seconds for {a:,} optimizer attempts, including the 31 saved updates of the final ordinary-KD arm. The recovery Job used {second:.3f} seconds for {b:,} further attempts. These two Jobs used {first+second:.3f} seconds once in the physical ledger. The accepted scientific dose was 2,794 optimizer updates, 725,472 fitting target presentations and 2,597,760 scored targets across 22 endpoints. Each original target entered once per endpoint.","",
        "The result is conditional on the frozen 127-update training tape, the stated student/teacher, λ=.025, the row-L2 encoder and the 28 released WikiText-2 validation articles. The 11 seeded pairs quantify initialization/stochastic variability under these conditions. The 8 pilot pairs were analyzed separately. The original kernel choice had earlier development exposure. An effect estimate here concerns this classical implementation and this schedule.","",
        f"Machine-readable source hashes, exact per-seed numerator fractions, every omission and the reviewed inference are in [CONFIRMATION-TABLES.json](CONFIRMATION-TABLES.json), SHA256 `{sha256(raw).hexdigest()}`. [Replay authorities and received objects](CONFIRMATION-INPUT.json) · [Analysis source](combined.py)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    sys.stdout.buffer.write(write_report(Path(sys.argv[1]).read_bytes()).encode())
