"""Read a whitelist of model fitting records from sealed archives without evaluation access."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import math
from statistics import median
from native import RELEASE, PLAN, GATE, BANK
from field_check import read_git, sha

OLD="043822603230d0141cc9ed166b3e53ca74cac868:handoff/language-minilm-v1/peer/w2-warm-r1-suffix/native-analysis.zip"
NEW="f3d3c867ca65bbd58615af3cd5eae2002fe760aa:handoff/language-minilm-v1/peer/w2-warm-perm-r1/native-analysis.zip"
ROOT="W2-WARM-PERM-R1/"
ARM=ROOT+"warm_sparse_r1_permuted/"
ORIG="W2-WARM-R1-SUFFIX/warm_sparse_r1_lambda4/"


def archive(ref,expected):
    source=read_git(ref)
    assert sha(source)==expected
    return ZipFile(BytesIO(source))


def main():
    native=archive(NEW,"4bcc8f8f08f332718faf3dd1656ffeeb6c98897001d032d634817326f2e1414d")
    old=archive(OLD,"783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225")
    for filename in ("assignment-plan.json","target-bank.json","aligned-teacher-capture.json","same-assignment-fit-only.json"):
        assert native.read(ROOT+filename)==read_git(RELEASE+filename)
    bank=json.loads(native.read(ROOT+"target-bank.json"))
    identity=json.loads(native.read(ROOT+"identity.json"))
    assert identity["assignment_sha256"]==PLAN and identity["gate_sha256"]==GATE and identity["target_bank_file_sha256"]==BANK
    m=json.loads((Path(__file__).resolve().parent/"map.json").read_bytes())["results"]["metadata"]
    assert identity["teacher_tensor_sha256"]==m["teacher_sha256"] and identity["device"]==m["teacher_device"]
    fresh=native.read(ARM+"restore.json")
    assert fresh==old.read(ORIG+"restore.json")==old.read("W2-WARM-R1-SUFFIX/warm_ordinary_kd/restore.json")
    restore=json.loads(fresh)
    assert all(restore[k]==v for k,v in m["shared_restore"].items())
    old_attempts=old.read(ORIG+"fit-attempts.jsonl")
    new_attempts=native.read(ARM+"fit-attempts.jsonl")
    earlier=[json.loads(r) for r in old_attempts.splitlines()]
    later=[json.loads(r) for r in new_attempts.splitlines()]
    assert len(earlier)==len(later)==127
    owners=0; norms=[[],[]]
    for offset,(a,b,bankrow) in enumerate(zip(earlier,later,bank["rows"],strict=True)):
        step=offset+128;ph=offset+1
        assert a["logical_step"]==b["logical_step"]==bankrow["step"]==step and a["batch_sha256"]==b["batch_sha256"]==bankrow["batch_sha256"]
        assert b["physical_attempt_arm"]==b["charged_global_attempt"]==ph
        assert b["owned_targets"]==a["owned_targets"]==b["values"]["valid_targets"]
        owners+=b["owned_targets"]
        for rec in (a,b):
            v=rec["values"];o=rec["observation"]
            assert v["optimizer_applied"] and o["outcome"]=="applied" and o["optimizer_step_calls"]==1
            assert o["adam_step_before"]==step-1 and o["adam_step_after"]==step
        av,bv=a["values"],b["values"]
        if step==128:
            assert all(av[k]==bv[k] for k in ("task_ce_sum","kd_sum","valid_targets")) and a["observation"]["amp_before"]==b["observation"]["amp_before"]
        ar,br=av["relation"],bv["relation"]
        assert all(ar[k]==br[k] for k in ("keys","pairs","triples"))
        assert br["pairs"]==bankrow["pair_indices"]
        assert br["target_control"]=={"step":step,"donor_step":bankrow["donor_step"],"aligned_sha256":bankrow["aligned_sha256"],
                                       "displaced_sha256":bankrow["displaced_sha256"],"native_live_aligned_matches_capture":True}
        if bankrow["pair_occurrences"]:
            for z,series in zip((ar,br),norms,strict=True):
                # 4 * mean(delta=1 Huber) gives derivative per individual ordered occurrence s-t.
                score_norm=math.sqrt(8*z["raw_losses"]["relation"])
                series.append(score_norm)
        else:
            assert step==164 and ar["raw_losses"]==br["raw_losses"]=={}
    assert owners==32779 and all(len(x)==126 for x in norms)
    l,r=[series[0] for series in norms]
    first=bank["rows"][0]
    delta=math.dist(first["aligned_values"],first["displaced_values"])
    angular=(l*l+r*r-delta*delta)/(2*l*r)
    assert -1<=angular<=1
    def summary(z):
        return {"median":median(z),"rms":math.sqrt(math.fsum(i*i for i in z)/len(z))}
    return dict(new_zip=NEW,old_zip=OLD,new_fit_journal_sha256=sha(new_attempts),old_intact_fit_journal_sha256=sha(old_attempts),restore_sha256=sha(fresh),
                all_three_restore_files_identical=True,matching_initial_cpu_cuda_rng_scaler_optimizer_student=True,
                first_ordinary_ce_kd_values_bit_identical_as_serialized_numbers=True,journal_count=len(later),applied=127,extra_attempts=0,
                owner_count=owners,live_acquired_target_vector_hash_and_donor_hash_checked_rows=127,empty=164,
                first_native_ordered_score_adjoint_norm={"aligned":l,"broken":r,"ratio":r/l,"displacement":delta,"between_cosine_from_squared_norms":angular},
                native_actual_separate_trajectories_ordered_score_adjoint_norm={"aligned":summary(norms[0]),"broken":summary(norms[1])},
                distinct_parameter_space_gradient_from_actual_native_trajectory="unavailable",new_evaluation_members_read=0)


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False,indent=2))
