"""Exercise the full receiver on a temporary 16-arm native-format fixture. No new scores or model."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import subprocess

from blind import ARMS, PANEL, PUBLIC_FIELDS, ROSTER_SHA, STUDY, TAPE, canonical, sha
from custody import Escrow, write_once
from export import validate_public
from receive import EXACT, OBJECTIVE, PILOT, REG, TEACHER, receive
from test_blind import fails, fixture

ROOT=Path(__file__).resolve().parents[3]
def git(spec):
    return subprocess.check_output(["git","show",spec],cwd=ROOT)
def put(base,name,obj,as_bytes=False):
    p=base/name;p.parent.mkdir(parents=True,exist_ok=True)
    b=obj if as_bytes else canonical(obj)
    p.write_bytes(b)
    return sha(b)

def smoke(work):
    roster=json.loads(git("139f918:workstreams/tensor_networks/language_small_effect_roster/roster.json"))
    initial=json.loads(git("fa34bb2:workstreams/tensor_networks/language_small_effect_roster/initialization.json"))
    board=json.loads(git("ff526e8:workstreams/reviewer/language_small_effect/thresholds.json"))
    ref=json.loads((Path(__file__).parent/"reference.json").read_bytes())
    wit=git("ffdc028:handoff/language-pair-coverage-v1/gmatch/runner/training-witness.json")
    steps=json.loads(wit)["steps"];put(work,"fit-witness.json",wit,True)
    old=git("4d6b6ce:handoff/language-utility-v1/peer/native-analysis.zip")
    hist=ZipFile(BytesIO(old)).read("W2-LU1-R1/registered_trig_r1/optimizer-steps.jsonl").splitlines()
    rel=[{k:json.loads(b)["values"]["relation"][k] for k in ("keys","pairs","triples")} for b in hist]
    gate={"execution_id":STUDY,"status":"authorized","roster_sha256":ROSTER_SHA,"fit_tape_sha256":TAPE,"development_ownership_sha256":PANEL,
          "private_local_endpoint_escrow":True,"protected_lanes":False,"max_invocations":1,"source_sha256":{"mock":sha(b"mock")},"registration_sha256":REG,"pre_pilot_sha256":PILOT}
    gsha=put(work,"gate.json",gate)
    _identity={"source_sha256":gate["source_sha256"],"gate_sha256":gsha,"teacher_sha256":TEACHER,"dependencies":{"objective":OBJECTIVE,"exact_route":EXACT},
               "fitting_tape_donor":209837,"fit_tape_sha256":TAPE,"development_ownership_sha256":PANEL,"roster_sha256":ROSTER_SHA}
    put(work,"identity.json",_identity)
    put(work,"registered-pilot-plan.json",dict(ordered_pilot=roster["pilot"],shared_fit_tape_sha256=TAPE,development_ownership_sha256=PANEL))
    ledger=[dict(event="launch",gate_sha256=gsha)]
    public=[];seals=[];count=0
    for ix,row in enumerate(roster["pilot"]):
        seed=row["master_seed"];pp=f"escrow/seed-{seed}/";ini=initial["rows"][ix]
        init=ini["native_student_tensor_sha256"]
        base={**{k:row[k] for k in ("initialization_seed","dropout_seed")},"seed":seed,"student_initialization_sha256":init,
              "rng":{"cpu":ini["native_cpu_rng_sha256_after_paired_dropout_seed"],"cuda":"nonce"},"cold_start":True,"checkpoint_donor":None,"optimizer_empty":True}
        ist=put(work,pp+"initial-state.json",base)
        comps={}
        for arm in row["arm_order"]:
            f=pp+arm+"/";label=f"seed-{seed}/{arm}"
            put(work,f+"restore.json",base)
            ck=put(work,f+"student.latest.pt",str((ix,arm)).encode(),True)
            size=(work/(f+"student.latest.pt")).stat().st_size
            js=[]
            for i,step in enumerate(steps,1):
                count+=1
                js.append(dict(logical_step=i,charged_attempt=count,arm_attempt=i,owned_targets=step["owned_targets"],batch_sha256=step["batch_sha256"],
                               reference_relation_sha256=step["relation_sha256"],pair_occurrences=step["pair_occurrences"] if arm==ARMS[1] else 0,
                               values=dict(valid_targets=step["owned_targets"],optimizer_applied=True,relation=rel[i-1] if arm==ARMS[1] else None),
                               observation=dict(outcome="applied",optimizer_step_calls=1,adam_step_before=i-1,adam_step_after=i)))
                ledger.append(dict(event="update_attempt",gate_sha256=gsha,logical_step=i,global_attempt=count,expected_owned_targets=step["owned_targets"],arm=label))
            jsha=put(work,f+"fit-attempts.jsonl",b"\n".join(map(canonical,js))+b"\n",True)
            ep=fixture(ref,label,.25+(0 if arm==ARMS[0] else (ix-3)/8192))
            ep_sha=put(work,f+"endpoint-0127.json",ep)
            ash=[]
            for i,(r,x) in enumerate(zip(ep["articles"],ref["articles"],strict=True)):
                ash.append(put(work,f+f"dev-step-0127/article-{i:02d}.json",r))
                ledger.append(dict(event="evaluation_attempt",gate_sha256=gsha,logical_step=127,doc_id=x["id"],owned_targets=x["owned"],arm=label))
            report=dict(arm=arm,seed=seed,label=label,coefficient=0 if arm==ARMS[0] else .025,scientific_updates=127,owned_training_targets=32976,
                        relation_occurrences=0 if arm==ARMS[0] else 507,physical_attempts=127,physical_training_target_presentations=32976,verified_amp_skips=0,
                        fit_tape_sha256=TAPE,ownership_sha256=PANEL,initialization_sha256=init,teacher_sha256=TEACHER,checkpoint_sha256=ck,
                        checkpoint_bytes=size,fit_attempts_sha256=jsha,initial_state_sha256=ist,setup_wall_s=1.,fit_wall_s=1.)
            put(work,f+"fit-receipt.json",report)
            report.update(owned_development_targets=118080,endpoint_sha256=ep_sha,article_sha256=ash)
            comps[arm]=put(work,f+"complete.json",report);public.append({k:report[k] for k in ("seed","arm","initialization_sha256")})
        seal=dict(seed=seed,index=row["index"],arm_order=row["arm_order"],initialization_sha256=init,teacher_sha256=TEACHER,fit_tape_sha256=TAPE,
                  development_ownership_sha256=PANEL,arm_complete_sha256=comps,paired_initial_state_sha256=ist)
        seals.append(dict(seed=seed,seal_sha256=put(work,pp+"seal.json",seal)))
    ledger.append(dict(event="exit",status="complete",gate_sha256=gsha))
    put(work,"budget.jsonl",b"\n".join(map(canonical,ledger))+b"\n",True)
    status=dict(execution_id=STUDY,status="complete",development_values_released=False,gate_sha256=gsha,pairs_completed=8,arms_completed=16,
                pairs=seals,sealed_arms=public,source_sha256=gate["source_sha256"],physical_attempts_precharged=count,development_targets_precharged=16*118080,
                pid=12345,native_invocation_wall_s=800.)
    ssha=put(work,"public-status.json",status)
    outer=canonical(dict(elapsed_process_s=801.,gate_sha256=gsha,exit_code=0,hard_timeout=False,job_active_processes_at_exit=0,total_wall_cap_s=1200,started_utc="2000-01-01",finished_utc="2000-01-02",launcher_pid=126,native_pid=12345))
    proc=canonical(dict(native_pid=12345,gate_sha256=gsha))
    meter=dict(schema=STUDY+"-charge-v1",gate_sha256=gsha,native_pid=12345,native_status_sha256=ssha,outer_job_sha256=sha(outer),
               process_sha256=sha(proc),process_exit_code=0,all_pilot_invocations=1,complete=True,all_pilot_gpu_wall_s=801.,non_pilot_wave_charged_s=737.7542274000589,other_outstanding_reservations_s=0.)
    def verify():
        return receive(Escrow(work),roster,board,ref,gsha,meter,outer,proc,initial)
    out=verify()
    assert set(out)==PUBLIC_FIELDS and out["confirmation_n"]==8
    # Invalid alterations of native files fail even when a structurally valid replacement is supplied.
    def fault(path,new):
        original=path.read_bytes();path.write_bytes(new)
        try:fails(verify)
        finally:path.write_bytes(original)
    names=list((work/"escrow").glob("seed-*"))
    fault(names[0]/"seal.json",(names[1]/"seal.json").read_bytes())
    fault(names[0]/ARMS[0]/"dev-step-0127"/"article-00.json",(names[0]/ARMS[0]/"dev-step-0127"/"article-01.json").read_bytes())
    fault(names[0]/ARMS[1]/"student.latest.pt",b"alter")
    fault(work/"public-status.json",canonical({**status,"status":"paused_partial"}))
    extra={**out,"mean_nll":.001}
    for leaked in (extra,{**out,"status":"candidate was better"},{**out,"scope":{"mean":-1}},
                   {**out,"complete_pairs":[1]*8},{**out,"complete_pairs":True},{**out,"sigma_upper90_nats":0},
                   {**out,"confirmation_n":64},{**out,"source_sha256":"a"*64}):
        fails(lambda:validate_public(leaked,board,out["source_sha256"]))
    destination=work.parent/"smoke-allowlisted.json"
    write_once(destination,out);write_once(destination,out)
    fails(lambda:write_once(destination,{**out,"sample_sd_nats":out["sample_sd_nats"]+.001}))
    result=dict(synthetic=True,pairs=8,arms=16,trace_rows=2032,owner_sidecars=448,checked_outbound_fields=len(out),
                changed_seed_or_owner_or_checkpoint_or_partial_or_wrong_sd_rejected=True,atomic_idempotent=True,
                extra_nested_text_arm_or_forged_sizes_rejected=8,private_fields_not_returned="mean_nll" not in out and set(extra)!=PUBLIC_FIELDS)
    return result

if __name__=="__main__":
    with TemporaryDirectory() as d:
        root=Path(d)/"escrow-study";root.mkdir()
        print(json.dumps(smoke(root),indent=2))
