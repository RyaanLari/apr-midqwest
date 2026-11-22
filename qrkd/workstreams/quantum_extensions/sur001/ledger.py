"""Compute physical acquisition counts, prospective ledger and conservative setup bounds."""
import json
from pathlib import Path

from decide import read,break_even
from common import BANKS,TARGETS,ROLES,fit_path,save


def ledger(out):
    totals={"fit_label_values":0,"fit_label_pair_vjps":0,"fit_landmark_pair_values":0,
            "diagnostic_exact_equivalent_value_terms":0,"diagnostic_exact_equivalent_vjp_terms":0,
            "timing_exact_equivalent_value_terms":0,"timing_exact_equivalent_vjp_terms":0}
    setup={}
    for name in BANKS:
        for target in TARGETS:
            residual={}
            for role in ROLES:
                r=read(fit_path(out,name,target,role)/"receipt.json")
                labeled=0.;timed=0.
                for stage,s in r["stages"].items():
                    a=s["physical_shared_label_acquisition"]
                    totals["fit_label_values"]+=a["pair_values"]
                    totals["fit_label_pair_vjps"]+=a["pair_vjps"]
                    totals["fit_landmark_pair_values"]+=s["methods"]["NY"]["oracle_pair_values"]
                    labeled+=sum(a[k] for k in ("adapter_s","value_s","vjp_s"))
                    timed+=sum(v["fit_s_excluding_shared_labels"]+v["serialization_s"] for v in s["methods"].values())
                residual[role]=max(0.,r["fit_wall_seconds"]-labeled-timed)
            setup[name+"/"+target]=residual
    for phase in ("fit","validation","late"):
        for p in (out/phase).glob("*.json"):
            d=read(p)
            for c in d["records"].values():
                for q in c["evaluation_queries"].values():
                    totals["diagnostic_exact_equivalent_value_terms"]+=q["exact_value_pairs"]
                    totals["diagnostic_exact_equivalent_vjp_terms"]+=q["exact_vjp_pair_terms"]
                t=c["timing"];q=t["live_query_counts_per_call"];N=t["timed_calls_per_route"]
                totals["timing_exact_equivalent_value_terms"]+=N*(q["teacher_value_oracle"]+q["student_value_oracle"])
                totals["timing_exact_equivalent_vjp_terms"]+=N*q["student_cross_or_pair_vjp_terms"]
    price=read(out/"frontier.json")
    bounded={}
    for key,methods in price.items():
        bounded[key]={}
        for route,c in methods.items():
            domain=route.split("/")[1]
            roles=ROLES if domain=="both" else ("student",) if domain=="student_only" else ("teacher",)
            # An attributable setup-only timing is absent. Charge the full unallocated shared
            # role-level cost as an upper bound, including any reserve-only setup for a stale fit.
            overhead=sum(setup[key][r] for r in roles)
            one=c["costs"]["1"]
            start=one["candidate_fit_only_s"]-one["exact_s"]
            delta=c["marginal_candidate_s"]-c["marginal_exact_s"]
            bounded[key][route]=dict(unallocated_role_upper_s=overhead,fit_lower_break_even=c["break_even_fit_uses"],
                                     fit_upper_break_even=break_even(start+overhead,delta))
    return dict(counts=totals,unallocated_wall_upper_by_role=setup,standalone_overhead_sensitivity=bounded,
                cost_scope="The direct frozen oracle and Nyström cross-kernels have separate use cases. Counts are logical pair outputs or derivative terms, batched on CPU. Analytic standalone predictions do not call a target service. Actual external/QPU calls = 0.")


if __name__=="__main__":
    import sys
    out=Path(sys.argv[1])
    save(out/"ledger.json",ledger(out))
