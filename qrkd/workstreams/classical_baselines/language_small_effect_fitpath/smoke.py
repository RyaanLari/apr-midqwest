"""Full-cohort synthetic smoke with the actual witness ownership counts."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import reduce as f

HERE = Path(__file__).resolve().parent


def synthetic(root, recovered, auth, witness):
    rows_by_step = witness["steps"]
    plans = {k:{"keys":[],"pairs":[(0,1),(1,2),(0,1),(2,3)][:k],"triples":[]} for k in (3,4)}
    for row in rows_by_step:
        row["relation_sha256"] = f.digest(plans[row["pair_occurrences"]])
    meter = {"first_job":0,"recovery":0}
    for cell in auth["cells"]:
        seed,index,arm,stage = (cell[k] for k in ("seed","index","arm","stage"))
        path = f.trace_path(root if stage=="first_job" else recovered,seed,arm)
        path.parent.mkdir(parents=True)
        trace = []
        for source in rows_by_step:
            step,n = source["step"],source["owned_targets"]
            copied = index==11 and arm==f.KD and step<=31
            resumed = index==11 and arm==f.KD and step>31
            charge = "first_job" if copied else stage
            meter[charge] += 1
            candidate = arm==f.R1
            ce = (7. + (127-step)/256 + (index/2.**20 if step>=86 and candidate else 0.))*n
            kl = (2. + (127-step)/128 + (-index/2.**19 if step>=86 and candidate else 0.))*n
            pairs=source["pair_occurrences"] if candidate else 0
            raw = .02 if candidate else 0.
            relation = {**plans[pairs],"raw_losses":{"relation":raw}} if candidate else None
            obj=(.5*ce+.5*kl)/n + cell["coefficient"]*raw
            observation = {"optimizer_step_calls":1,"adam_step_before":step-1,"adam_step_after":step,
                           "outcome":"applied","amp_found_inf":[["cuda:0",0.]],"retry_rng_hashes":None,
                           "amp_before":{"scale":65536.},"amp_after":{"scale":65536.}}
            body = {"logical_step":step,"charged_attempt":meter[charge],"arm_attempt":step,
                    "owned_targets":n,"batch_sha256":source["batch_sha256"],
                    "reference_relation_sha256":source["relation_sha256"],"pair_occurrences":pairs,
                    "observation":observation,"values":{"task_ce_sum":ce,"kd_sum":kl,"objective":obj,
                    "valid_targets":n,"optimizer_applied":True,"scale_before":65536.,"scale_after":65536.,
                    "relation":relation}}
            if resumed:
                body["physical_segment"]="recovery"
            trace.append((json.dumps(body)+"\n").encode())
        raw = b"".join(trace)
        path.write_bytes(raw)
        cell["fit_attempts_sha256"]=f.sha(raw)
        if index==11 and arm==f.KD:
            original = f.trace_path(root,seed,arm)
            original.parent.mkdir(parents=True)
            pfx = b"".join(trace[:31])
            original.write_bytes(pfx)
            auth["original_prefix"].update(sha256=f.sha(pfx), bytes=len(pfx))
    assert meter == {"first_job":2571,"recovery":223}


def main():
    auth = json.loads((HERE/"AUTHORITY.json").read_bytes())
    witness_file = subprocess.check_output(["git","cat-file","blob",
        "1a6da82:workstreams/experiments/language_utility/analysis/training-witness.json"],cwd=HERE.parents[2])
    assert f.sha(witness_file)==auth["witness_sha256"]
    witness = json.loads(witness_file)
    with TemporaryDirectory(dir=HERE) as temp:
        root,recovery = Path(temp)/"job1",Path(temp)/"job2"
        synthetic(root,recovery,auth,witness)
        result,packed=f.reduce(auth,witness,root,recovery)
        assert result["paired_seeds"]==11 and result["applied_updates"]==2794
        assert result["owned_fitting_targets"]==725472 and result["verified_amp_skips"]==0
        assert result["first_update_match_counts"]=={"ce":11,"temperature_squared_teacher_kl":11}
        assert len(packed)==22 and all(len(a["records"])==127 for a in packed)
        assert all(f.digest(a["attempt_audit"])==a["attempt_audit_sha256"] for a in packed)
        pfx = next(a for a in packed if a["seed"]==auth["original_prefix"]["seed"] and a["arm"]==f.KD)
        assert pfx["attempt_audit"][30][:6]==[31,31,2571,"first_job",None,witness["steps"][30]["owned_targets"]]
        assert pfx["attempt_audit"][31][:6]==[32,32,1,"recovery","recovery",witness["steps"][31]["owned_targets"]]
        assert all(a["attempt_audit"][0][-1] is None for a in packed if a["arm"]==f.KD)
        outcomes=result["seed_paired_descriptive_pointwise_intervals"]
        assert outcomes["late_minus_early"]["ce"]["mean"] == 6/2.**20
        assert outcomes["late_minus_early"]["temperature_squared_teacher_kl"]["mean"] == -6/2.**19
        assert outcomes["early"]["ce"]["exact_zero"]==11
        assert outcomes["late_minus_early"]["ce"]["positive"]==11
        assert outcomes["late_minus_early"]["temperature_squared_teacher_kl"]["negative"]==11
        for i,r in enumerate(result["by_seed"],1):
            assert r["R1_minus_KD"]["late_minus_early"]["ce"]==i/2.**20
            assert abs(r["R1_minus_KD"]["late_minus_early"]["native_total_objective"]+i/2.**21)<2e-15
        missing = f.block([f.Fit(1,319,None,627.,4.,4)],[(1,319,True,"first_job")],1,1,319)
        assert missing["ce_per_owned"] is None and missing["equal_applied_update_mean_native_objective"]==4
        path = f.trace_path(root,auth["original_prefix"]["seed"],f.KD)
        path.write_bytes(path.read_bytes()+b"\n")
        try:
            f.reduce(auth,witness,root,recovery)
        except ValueError as error:
            assert "Digest mismatch" in str(error)
        else:
            raise AssertionError("A changed original prefix was accepted")
    print("Synthetic full 11 pairs, retained 31+96 prefix, fit numerator weighting and fallback passed.")


if __name__=="__main__":
    main()
