"""Compare a teacher's 28 article numerators to two archived ordinary-KD checkpoints."""
from hashlib import sha256
import json
import math
from pathlib import Path

from check_reference import EXCLUDE, article_totals, key_sha

HERE=Path(__file__).resolve().parent


def check(condition, why):
    if not condition:
        raise ValueError(why)


def verify_total(actual, expected):
    check(type(actual["owned"]) is int and actual["owned"]==expected["owned"], "Incorrect target denominator")
    check(abs(actual["nll_sum"]-expected["nll_sum"])<=max(1e-9,1e-13*abs(expected["nll_sum"])), "NLL sum disagrees")
    check(abs(actual["mean_nll"]-expected["mean_nll"])<=1e-12, "Mean NLL disagrees")
    check(math.isclose(actual["ppl"],expected["ppl"],abs_tol=0,rel_tol=1e-12), "PPL disagrees")


def comparisons(teacher_rows, reported):
    """Each input row has keys id, owned, nll_sum and owned_key_sha256 from native records."""
    owners=json.loads((HERE/"owners.json").read_bytes())
    controls=json.loads((HERE/"controls.json").read_bytes())["controls"]
    for row,spec in zip(teacher_rows,owners["articles"],strict=True):
        name,n=spec["id"],spec["owned"]
        check(row["id"]==name and row["owned"]==n and type(row["owned"]) is int, "Misaligned teacher article")
        check(row["owned_key_sha256"]==key_sha([(name,i) for i in range(1,n+1)]), "Article owner keys mismatch")
        check(math.isfinite(row["nll_sum"]) and row["nll_sum"]>=0, "Invalid article NLL")
    primary=article_totals(teacher_rows)
    verify_total(reported,primary)
    output={}
    for pop,keep in (("primary_28",lambda r:True),("sensitivity_26",lambda r:r["id"] not in EXCLUDE)):
        teacher=[r for r in teacher_rows if keep(r)]
        reference=article_totals(teacher)
        output[pop]={"teacher":reference}
        for label,state in controls.items():
            student=[r for r in state["by_article"] if keep(r)]
            paired=[]
            for t,s in zip(teacher,student,strict=True):
                check(t["id"]==s["id"] and t["owned"]==s["owned"],"Wrong paired article")
                gap=s["nll_sum"]-t["nll_sum"]
                paired.append({"id":t["id"],"owned":t["owned"],"student_minus_teacher_nll_sum":gap,
                               "student_minus_teacher_mean_nll":gap/t["owned"]})
            delta=math.fsum(r["student_minus_teacher_nll_sum"] for r in paired)/reference["owned"]
            signed=state[pop]["mean_nll"]-reference["mean_nll"]
            check(abs(delta-signed)<1e-12,"Pairing residual")
            output[pop][label]={"student":state[pop],"student_minus_teacher_nats":delta,"student_to_teacher_ppl_ratio":math.exp(delta),
                "articles_student_higher_nll":sum(r["student_minus_teacher_nll_sum"]>0 for r in paired),
                "articles_equal":sum(r["student_minus_teacher_nll_sum"]==0 for r in paired),"paired":paired}
    return output


def smoke():
    controls=json.loads((HERE/"controls.json").read_bytes())["controls"]
    cold=controls["cold_ordinary_kd"]
    rows=[dict(r,owned_key_sha256=key_sha([(r["id"],i) for i in range(1,r["owned"]+1)])) for r in cold["by_article"]]
    result=comparisons(rows,cold["primary_28"])
    assert result["primary_28"]["cold_ordinary_kd"]["student_minus_teacher_nats"]==0
    assert result["sensitivity_26"]["cold_ordinary_kd"]["articles_equal"]==26
    try:
        comparisons(rows[::-1],cold["primary_28"])
    except ValueError:
        pass
    else:raise AssertionError("Expected wrong-article rejection")
    wrong=dict(cold["primary_28"],owned=118108)
    try:
        comparisons(rows,wrong)
    except ValueError:
        pass
    else:raise AssertionError("Expected raw-token denominator rejection")
    return True


if __name__=="__main__":
    print(json.dumps({"matched_reference_fixture":smoke(),"new_teacher_scores":0}))
