"""Render the domain-specific quantitative independent review from the signed raw summary."""
import argparse
import json
from pathlib import Path

def render(m):
    out=["# SHOT-002 and F02 independent review • 2026-11-22 UTC","",
         "This review covers simulated first-wire Hilbert–Schmidt relations in two fixed train/development experiments. The reviewer preregistered seed 104759 before inspecting its outcomes. The independent optimizer loop reproduced six full training trajectories and 408 actual optimizer updates. The complete panel verifier rehashed every optimizer archive and verified the final tensor, state counters, loss history, initialization, shared teacher and ordered pair tape. The original producer disclosed the first seed’s q64 and exact MNIST scores before this review. [Review registration](../shot002_review/PROTOCOL.md) · [Executable checks](../shot002_review/audit.py) · [Measurements](../shot002_review/measurements.json)",""]
    for domain,label,unit,scale in (("mnist","MNIST","percentage points",100),("wikitext","WikiText-2","nats/token",1)):
        d=m["domains"][domain]
        out.extend([f"## {label}","",f"The verified panel contains {d['fits']} fits and {d['updates']:,} optimizer updates. Positive effects favor the sampled method. The main intervals are paired Student intervals with five-dose Bonferroni control per corpus. Shot counts below cover each complete registered training trajectory. Physical and Gaussian modes both ran in classical software.","",
              f"| Shots per setting | Physical minus exact benefit ({unit}) | 95% simultaneous interval | Fixed-start angle SNR | Modeled shots per fit, range |",
              "|---:|---:|---:|---:|---:|"])
        for q in d["costs"]:
            val=next(r["simultaneous"] for r in d["contrasts"] if r["arm"]=="physical_"+str(q["q"]) and r["ref"]=="exact")
            lo,hi=val["ci"]
            out.append(f"| {q['q']:,} | {scale*val['mean']:+.5f} | [{scale*lo:+.5f}, {scale*hi:+.5f}] | {q['physical_first_start_l2_snr']:.2f} | {q['physical_shot_range'][0]:,}–{q['physical_shot_range'][1]:,} |")
        primary=[r for r in d["contrasts"] if r["simultaneous"]]
        equivalent=[r["arm"].split("_")[1] for r in primary if r["simultaneous"]["interpretation"]=="equivalent"]
        noninferior=[r["arm"].split("_")[1] for r in primary if r["simultaneous"]["interpretation"]=="noninferior"]
        out.extend(["", "The simultaneous intervals meet both sides of the quality margin at q = "+(", ".join(equivalent) or "none")+".",
                    "The one-sided noninferiority rule alone is met at q = "+(", ".join(noninferior) or "none")+"."])
        exact=next(r["nominal"] for r in d["contrasts"] if r["arm"]=="exact" and r["ref"]=="anchor")
        out.extend(["",f"The exact relation versus the native output-loss anchor changed the endpoint by {scale*exact['mean']:+.5f} {unit}, nominal paired 95% interval [{scale*exact['ci'][0]:+.5f}, {scale*exact['ci'][1]:+.5f}]."])
        diffs=[r for r in d["contrasts"] if r["arm"].startswith("physical_") and r["ref"].startswith("gaussian_")]
        distinct=[r["arm"] for r in diffs if r["nominal"]["ci"][0]>0 or r["nominal"]["ci"][1]<0]
        out.append(f"Of five separately reported physical versus Gaussian comparisons, {len(distinct)} nominal paired intervals exclude zero"+(f" ({', '.join(distinct)})." if distinct else "."))
        q0,q1=d["costs"][0],d["costs"][-1]
        out.extend(["",f"Across seeds, the mean same-start relative native-feature gradient error was {q0['mean_first_native_rel_error']:.4g} at the smallest dose and {q1['mean_first_native_rel_error']:.4g} at the largest. The corresponding relative errors of the actual first Adam displacement were {q0['mean_actual_adam_step_rel_error']:.4g} and {q1['mean_actual_adam_step_rel_error']:.4g}. The SNR column uses the exact grouped-angle gradient norm divided by the square root of its empirical conditional covariance trace across 256 fresh replicas at seed 104759. Other seeds and later training states can have different signals.",""])
    cs=m["domains"]["mnist"]["cache_costs"]
    out+=["## Cache and resource accounting","",
      "The costs use q-weighted basis measurements. With R participating semantic rows and a self-pair indicator I, fresh student settings cost 3R(10+I) and teacher settings 3R(1+I), each normalized to q shots. These counts charge X/Y/Z, the separate opposite endpoint, paired occurrence shifts and independent diagonal twins. Repeated pair indices share row measurements. Summing commuting input features into four angles makes the shifts apply to those grouped Ry occurrences. The shot count of a physical QPU was zero.","",
      "| Four-update repeated tape | Modeled shots per fit |","|---|---:|"]
    for key,c in cs.items():
        out.append(f"| {key} | {min(c['shots']):,}–{max(c['shots']):,} |")
    out+=["","| Cache comparison | Mean accuracy effect (pp) | Nominal paired 95% interval (pp) |","|---|---:|---:|"]
    for row in m["domains"]["mnist"]["contrasts"]:
        if row["lane"]=="cache":
            cell=row["nominal"]; lo,hi=cell["ci"]
            out.append(f'| {row["arm"]} vs {row["ref"]} | {100*cell["mean"]:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] |')
    out+=["","Target-only reuse holds the frozen teacher, input identity and measurement sample constant across four visits; this correlates target noise across updates. In the independent real repeated batch, switching the semantic key forced a new teacher measurement. Keeping both sampled sides fixed reused exactly the same native cotangent after the live angle had moved. Each block’s first call and all fresh student-side VJPs were charged. Cache quality uses four paired seeds and a changed tape; the complete nominal contrasts are in the measurements.","",
          "The analytic check gives the first-wire Bloch vector (sin θ₀ sin θ₁, 0, cos θ₀). Differentiating both endpoints and accumulating self and repeated pairs agreed with the finite-state library to 5.55×10⁻¹⁷ in the angle gradient. Central differences differed by at most 4.45×10⁻¹². Independent held-state physical and Gaussian samplers matched the signed-basis variance (1−μ²)/q and the exact mean gradient within the preregistered Monte Carlo checks. [Closed-form witness](../shot002_review/witness.py) · [Same-state variance](../shot002_review/resolution.py)","",
          "## Scope","",
          "MNIST uses 8,192 fit and 2,048 fixed development examples over 128 B16 updates with a frozen trained teacher, eight shared seeds and a 0.025 relation weight. WikiText-2 uses a compact six-layer width-64 model, 24 fit and 24 disjoint development prefixes, 368 training targets over eight updates and 552 development targets per seed, with three paired seeds. Both statistical analyses condition on one corpus sample and protocol. The simulations omit hardware error, scheduling, readout calibration and circuit latency. A shot budget that preserves a development endpoint does not establish improvement over the native anchor or a minimum universal SNR. Raw receipts retain negative results and all centered Gaussian controls.","",
          "Train and procedure sources are shared with the producer. The independent review used its own optimizer, analytic first-wire derivation, cohort/interval reductions and archive checks. Raw local evidence is in `artifacts/shot002-review-r1-20261122` of the reproduction worktree, with producer data in the experiments role’s `artifacts/shot002-t1-{mnist,wikitext}` directories. [Review checks](../shot002_review/PROTOCOL.md)"]
    return "\n".join(out)+"\n"

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("measurements",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_bytes(render(json.loads(a.measurements.read_bytes())).encode())
