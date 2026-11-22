"""Assemble the completed preregistered REV-002 result without rerunning model selection."""
import json
import math
from pathlib import Path
from statistics import mean,median
import sys
from train import CFG,read,save,h
def quant(xs):
    if not xs:return None
    return {"n":len(xs),"min":min(xs),"mean":mean(xs),"median":median(xs),"max":max(xs)}
def summarize(path):
    diagnostics=read(path/"diagnostics.json");inference=read(path/"inference.json");economic=read(path/"cost_and_weight_fd.json")
    quality=read(path/"quality.json");arms=CFG["arms"]
    first=diagnostics["first_gradients_and_updates"];columns={}
    for arm in arms:
        final=[r for r in quality["rows"] if r["arm"]==arm and r["step"]==64 and r["view"]=="shifted"]
        grad=[first[f"{r['seed']}/{arm}"] for r in final]
        initial=[r["result"]["clean"] for r in diagnostics["cells"] if r["arm"]==arm and r["step"]==0 and "clean" in r["result"]]
        last=[r["result"]["shifted"] for r in diagnostics["cells"] if r["arm"]==arm and r["step"]==64 and "shifted" in r["result"]]
        def numerical(cells):
            return {"n":len(cells),"both_roles_passed":sum(bool(c["joint_numerical_pass"]) for c in cells),"student_rmse":quant([c["student"]["rmse"] for c in cells]),"teacher_rmse":quant([c["teacher"]["rmse"] for c in cells]),"student_relative_jacobian":quant([c["student"]["signed_endpoint_vjp"]["relative"] for c in cells if c["student"]["signed_endpoint_vjp"]["relative"] is not None]),"per_image_aggregated_huber_relative":quant([c["shared_huber_vjp"]["relative"] for c in cells if c["shared_huber_vjp"]["relative"] is not None])}
        columns[arm]={"accuracy":quant([r["correct"]/r["count"] for r in final]),"ce":quant([r["mean_ce"] for r in final]),"first_total_gradient_relative":quant([g["g"]["relative"] for g in grad if g["g"]["relative"] is not None]),"first_adam_update_relative":quant([g["delta"]["relative"] for g in grad if g["delta"]["relative"] is not None]),"initial":numerical(initial),"shifted_final":numerical(last),"quality_comparison":inference.get(arm),"cost_comparison":economic["resource"]["marginal_and_total"].get(arm)}
    fd=[d for c in diagnostics["cells"] if "shifted" in c["result"] for d in c["result"]["shifted"].get("independent_fd",[])]
    counter=[d for d in diagnostics["cells"] if "status" in d["result"]]
    gain=[]
    for rec in diagnostics["same_checkpoint_pre_post_refit"]:
        view="clean" if rec["step"]<=32 else "shifted"
        a=rec["immediately_before_refit"][view];b=rec["immediately_after_refit"][view]
        gain.append({"seed":rec["seed"],"step":rec["step"],"view":view,"student_old_rmse":a["student"]["rmse"],"student_new_rmse":b["student"]["rmse"],"student_old_rel":a["student"]["signed_endpoint_vjp"]["relative"],"student_new_rel":b["student"]["signed_endpoint_vjp"]["relative"],"old_pass":a["joint_numerical_pass"],"new_pass":b["joint_numerical_pass"]})
    return {"training_source":read(path/"setup.json")["run"]["commit"],"sealed_panel":quality["seal_sha256"],"matched_seeds":CFG["seeds"],"arm_results":columns,"registered_intervals":inference,"local_cost_dose":economic["resource"]["separately_charged_nystrom_provision"],"actual_value_direction_witnesses":len(fd),"max_scalar_value_error":max(d["coordinate_value_abs"] for d in fd),"max_scalar_fd_error":max(abs(d["ad"]-x) for d in fd for x in d["central_differences"]),"max_weight_fd_error":max(abs(d["ad"]-x) for d in economic["weight_finite_differences"] for x in d["fd"]),"diag_unavailable":counter,"same_checkpoint_refresh":gain,"official_scored":False}
if __name__=="__main__":
    path=Path(sys.argv[1]);z=summarize(path);save(path/"summary.json",z);print("summary",h((path/"summary.json").read_bytes()))
