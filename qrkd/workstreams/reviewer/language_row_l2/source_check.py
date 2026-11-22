"""Read immutable source, test admission/charging and exercise the native patch's failure paths."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import types

EXP = "c870a6960576dbf516b6a01f48984d67b1178cb0:workstreams/experiments/language_row_l2/"
CLS = "workstreams/classical_baselines/language_row_l2/"
GM = "4f8b52691dcf8a732eaf8cd3b38524c2b878c7c9:workstreams/experiments/language_strength_match/"
SOURCES = {"run_l2.py": EXP+"run_l2.py", "route.py": EXP+"route.py",
    "objective.py":"fefbd6bb6e0fed3913f9923af243dde5573aedad:"+CLS+"objective.py",
    "probe.py":"1cae52f7dba13395cc54e22e31741cdc35373f40:"+CLS+"probe.py",
    "geometry.py":"57c5f4d2fb79903f8d24b22d64e7ad36cf69c6a6:workstreams/tensor_networks/language_strength_match/calibration.py",
    "coordinator_protocol":"ff6d9babce5351590b50bbdddb68eb4bf44385b2:research/protocols/W2-L2-R1-registration.json",
    "classical_protocol":"0078ee2dfc572da19d0a1d2417bbd144aecfbadf:"+CLS+"PROTOCOL.md",
    "run_gmatch.py":GM+"run_gmatch.py","native_fit.py":GM+"native_fit.py"}

def blob(ref):
    return subprocess.check_output(["git","show",ref])

def sha(data):
    return hashlib.sha256(data).hexdigest()

def load(name, ref):
    value=types.ModuleType(name)
    value.__file__=str(Path(__file__).with_name(name+".py"))
    sys.modules[name]=value
    exec(compile(blob(ref),ref,"exec"),value.__dict__)
    return value

def refused(callback):
    try:
        callback()
    except (ValueError, RuntimeError):
        return True
    raise AssertionError("expected refusal")

def main():
    gate=json.loads(blob(EXP+"gate-template.json"))
    actual={k:sha(blob(v)) for k,v in SOURCES.items()}
    assert gate["source_sha256"]==actual
    assert not gate["conditional_fit_authorized"] and gate["status"]!="authorized"
    prev="a40d2012b9058275772f4fb4d66dfba921d568ae:handoff/language-pair-coverage-v1/peer/gmatch/NATIVE-ANALYSIS.json"
    prev_review="bb1e0fcd62de235dedb30740a4ab271ef85c7fc4:workstreams/reviewer/language_strength_match/TERMINAL_REVIEW.json"
    assert sha(blob(prev))==gate["prior_gmatch_terminal_sha256"] and sha(blob(prev_review))==gate["prior_gmatch_review_sha256"]
    route=load("route",SOURCES["route.py"])
    runner=load("row_l2_checked",SOURCES["run_l2.py"])
    fit=load("row_l2_fit_checked",SOURCES["native_fit.py"])
    witness=[dict(batch_sha256=str(i),owned_targets=c) for i,c in enumerate([319,256,256,256])]
    records=[]
    for med,decision in [(math.nextafter(.01,0.),False),(.01,True),(.1,True),(math.nextafter(.1,1.),False)]:
        for dev,actor in (("cpu","cpu"),("cuda","cuda:0")):
            ratios=[med/100,med,med,med*10]
            anchors=[dict(anchor_index=i,roster_sha256=str(i),owned_targets=r["owned_targets"],ordinary_l2=1.,
                          native_weighted_l2=.002,row_l2_weighted_l2=s,identity_verified=True,scalars_finite=True)
                     for i,(r,s) in enumerate(zip(witness,ratios))]
            value=dict(seed=209837,fit_tape_sha256=runner.TAPE,device=actor,model_updates=0,development_scores=0,anchors=anchors,
                       decision=dict(fixed_coefficient=.025,lower=.01,upper=.1,four_row_l2_to_base_ratios=ratios,
                                     median_row_l2_to_base=med,inside_registered_band=decision))
            assert runner.check_signal(value,witness,dev)==(med,decision)
            for key,bad in (("ordinary_l2",float("inf")),("row_l2_weighted_l2",0.),("roster_sha256","stale")):
                corrupt=deepcopy(value)
                corrupt["anchors"][0][key]=bad
                refused(lambda:runner.check_signal(corrupt,witness,dev))
            records.append([actor,med,decision])
    reached=sum(fit.capacity(i,i+3,3) for i in range(127))
    assert reached==127 and fit.capacity(127,130,3) is False
    for i in (0,126,127):
        refused(lambda:fit.capacity(i,i+4,4))
    refused(lambda:fit.capacity(126,131,3))
    sentinel=object()
    windows=tuple(object() for _ in range(4))
    arg=types.SimpleNamespace(family="trig_r1",slot=0,temperature=2,beta=.5,scale=1,relation_coefficient=.025)
    spec,loss,cal=dict(n_qubits=4,microbatch_rows=1),dict(huber_delta=1),{}
    before=lambda *x:sentinel
    fake=types.SimpleNamespace(_semantic_terms=before,evaluate=object())
    objective=types.SimpleNamespace(semantic_terms=lambda *x:sentinel)
    arm=route.native_with_row_l2(fake,objective)
    def call(): return arm.train_update(None,None,None,None,windows,0,spec,loss,arg,cal)
    def hook(pos): return fake._semantic_terms(0,0,windows[pos],arg,spec,loss,cal)
    for failure in ("wrong-window","repeated","exception","no-call"):
        def inject(*args):
            if failure=="wrong-window": hook(1)
            if failure=="repeated": hook(0);hook(0)
            if failure=="exception": hook(0);raise RuntimeError("injected")
            return {"relation":{}}
        fake.train_update=inject
        refused(call)
        assert fake._semantic_terms is before and arm.evaluate is fake.evaluate
    # Check the complete control-flow order without treating a mocked GPU as a measurement.
    import ast
    module=ast.parse(blob(SOURCES["run_l2.py"]))
    execute=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=="execute")
    branch=next(n for n in ast.walk(execute) if isinstance(n,ast.If) and ast.unparse(n.test)=="not passed")
    names=lambda body:{ast.unparse(x.func) for node in body for x in ast.walk(node) if isinstance(x,ast.Call)}
    assert names(branch.body)=={"no_fit_result"} and {"util.compile_plan","native_fit.train_one"}<=names(branch.orelse)
    return {"source_sha256":actual,"exact_git_blobs":SOURCES,"predecessor":prev,"predecessor_review":prev_review,
            "admission_adjacent_double_and_edges":records,"stale_zero_or_nonfinite_mutations_rejected":24,
            "route_faults_refused_and_restored":4,"capacity_with_three_early_skips":reached,
            "unscored_after_fourth_skip":True,"ineligible_branch_calls":sorted(names(branch.body)),
            "calibration_fit_model_calls":0,"candidate_training_model_calls":0}

if __name__=="__main__":
    Path(sys.argv[1]).write_bytes((json.dumps(main(),indent=2,allow_nan=False)+"\n").encode())
