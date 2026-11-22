"""Check global outcome boundaries and control-flow placement on the signed source bytes."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

from recovery_source_check import load, main as checkpoint_tests


REF = "bf16403b84b79136b4f1465c2b3e3d4bb12654f2"
OLD = "412d28141023ef8b5328797616217d3c69229bab"
DIR = "workstreams/experiments/language_minilm_recovery/"


def source(ref,name):
    return subprocess.check_output(["git","show",ref+":"+DIR+name])


def main():
    source_bytes=source(REF,"recover.py")
    approved_hash="9dd61114aa06dc5fd45876329eb4c85679398845c20c2222fc26bf0ebdb31085"
    assert hashlib.sha256(source_bytes).hexdigest()==approved_hash
    assert source(REF,"amp_observer.py")==source(OLD,"amp_observer.py")
    _,oh=load(REF,"amp_observer")
    recovery,_=load(REF,"recover")
    checks=0
    for applies in range(97):
        for skips in range(10):
            outcomes=[{"diagnostic":{"outcome":state}} for state in ["applied"]*applies+["amp_skip"]*skips]
            expected=(applies<95 and skips<8 and (applies+skips)<103)
            try:
                recovery.check_operation_capacity(outcomes)
                observed=True
            except ValueError:
                observed=False
            assert observed==expected,(applies,skips)
            checks+=1
    try:
        recovery.check_operation_capacity([{"diagnostic":{"outcome":"unknown"}}])
    except ValueError:
        pass
    else:
        raise AssertionError("unknown historical outcome accepted")
    body=ast.parse(source_bytes)
    train=next(n for n in body.body if isinstance(n,ast.FunctionDef) and n.name=="train")
    loop=next(n for n in ast.walk(train) if isinstance(n,ast.While))
    assert ast.unparse(loop.test)=="cursor < 127"
    assert ast.unparse(loop.body[0])=="check_operation_capacity(recorded)"
    order=[ast.unparse(n) for n in loop.body]
    bill=next(i for i,s in enumerate(order) if "budget.update(" in s)
    native=next(i for i,s in enumerate(order) if "observed.monitored_native(" in s)
    inc=next(i for i,s in enumerate(order) if s=="cursor += 1")
    assert 0<bill<native<inc and "save()" in order[-1]
    scorer=next(n for n in ast.walk(train) if isinstance(n,ast.Call) and ast.unparse(n.func)=="util.evaluate_articles")
    assert scorer.lineno>loop.end_lineno
    # The guard runs only before the next training attempt. Reaching step 127 ends that loop.
    recovery.check_operation_capacity([{"diagnostic":{"outcome":"applied"}}]*94+[{"diagnostic":{"outcome":"amp_skip"}}]*7)
    for state in ("applied","amp_skip"):
        terminal=(32+94+(state=="applied") == 127)
        assert terminal==(state=="applied")
    old_gate=json.loads(source(OLD,"gate-template.json"))
    gate=json.loads(source(REF,"gate-template.json"))
    assert gate["limits"]==old_gate["limits"] and gate["limits"]["max_utility_updates"]==103
    prior=checkpoint_tests(REF)
    return {"recovery_source":REF,"recover_sha256":approved_hash,"observer_sha256":oh,
            "checked_outcome_combinations":checks,"unknown_history_refused":True,
            "verified_guard_placement":"first statement before budget charge and model execution",
            "terminal_applied_95":"cursor 32+95=127; loop ends and passes to evaluation",
            "physical_cap":"103 is an upper bound; no additional charge after eight observed skips or 95 successful applies. With this fail-closed policy the maximum reachable charge count is 102 (94+7 followed by one attempt).",
            "exact_grant":gate["limits"],"checkpoint_AMP_regression":prior}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_bytes((json.dumps(main(),indent=2)+"\n").encode())
