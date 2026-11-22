"""Exercise the actual frozen warm control flow with injected model-independent state and failures."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch
from check import blob,info,tape,digest

WIT="090a4b3b51a7890a606375bcce0f3984be5d40ef:workstreams/tensor_networks/language_warm_suffix/full-suffix.json"
ROUTE=":workstreams/experiments/language_warm_suffix/"
ARM=("warm_ordinary_kd","warm_sparse_r1_lambda4")

class Budget:
    def __init__(self):
        self.attempts=self.eval_attempted=0
        self.log=[]
    def guard(self): pass
    def update(self,arm,step,count):
        assert self.attempts<262
        self.attempts+=1
        self.log.append((arm,step,count))
        return self.attempts

class Dummy:
    def parameters(self): return iter([types.SimpleNamespace(device="unused")])
    def state_dict(self): return {"opaque":1}

def load(ref):
    fn="native_suffix.py"
    module=types.ModuleType("tested_warm_native_suffix")
    exec(compile(blob(ref+ROUTE+fn),fn,"exec"),module.__dict__)
    return module

def verify(ref,root):
    mod=load(ref);row=info(WIT)["rows"]
    plan,truth=tape(root)
    assert len(row)==127
    for i,(step,raw,group) in enumerate(zip(row,plan,truth,strict=True)):
        assert step["step"]==128+i and digest(raw)==step["batch_sha256"] and step["owned_targets"]==sum(v["owned_targets"] for v in group)
        x=group[0]; sig={"keys":x["keys"],"pairs":x["pairs"],"triples":[list(p) for p in ((0,1,2),(1,2,3)) if max(p)<len(x["keys"])]}
        assert digest(sig)==step["relation_sha256"] and step["pair_occurrences"]==len(x["pairs"])
    assert row[36]["step"]==164 and row[36]["pair_occurrences"]==0
    real=blob(ref+ROUTE+"native_suffix.py")
    guard=mod.capacity
    for pre in range(4):
        assert all(guard(i,i+pre,pre) for i in range(127)) and guard(127,127+pre,pre) is False
    for i in [0,126,127]:
        try: guard(i,i+4,4)
        except ValueError: pass
        else: raise AssertionError("fourth skip allowed another step")
    ns=types.SimpleNamespace
    helper=ns(write_json=lambda *args:None);obs=ns(rng_state=lambda *args:("cpu","cuda"))
    def atomic(path,state): path.write_bytes(f"checkpoint {state['step']} {state['owned']}".encode())
    stateio=types.ModuleType("qrkd.training_io");stateio.atomic_save=atomic
    def replay(dirpath,always_skip=False):
        budget=Budget()
        class Paused(Exception): pass
        util=ns(Paused=Paused,append=lambda *args:None,sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest())
        restore_keys=[];evaluations=[]
        def init(*args):
            restore_keys.append(args[-1].name)
            return Dummy(),Dummy(),Dummy(),{"restore_sha256":"paired-historical"}
        def step(base,native,observer,t,s,o,amp,batch,pad,reg,trial,expected):
            global_step=expected["step"]
            arm=ARM[1] if trial.relation_coefficient else ARM[0]
            assert budget.log[-1]==(arm,global_step,expected["owned_targets"]) and batch==global_step
            skip=always_skip or (global_step in (129,215) and budget.log.count(budget.log[-1])==1)
            support=None if not trial.relation_coefficient else {"pairs":[None]*expected["pair_occurrences"]}
            return {"relation":support},{"outcome":"amp_skip" if skip else "applied","synchronized_native_step_s":.2,"allocator_peak_bytes":{"allocated":10,"reserved":20}}
        def eval_once(args,helper,base,native,budget,plan,bundle,arm,n,s,dirpath):
            assert n==254 and arm not in evaluations
            evaluations.append(arm);budget.eval_attempted+=118080
            return {"owned_targets":118080,"articles":[{"elapsed_wall_s":1.}]*28}
        util.evaluate_articles=eval_once
        cuda=ns(synchronize=lambda d:None,reset_peak_memory_stats=lambda d:None,max_memory_allocated=lambda d:100,max_memory_reserved=lambda d:200)
        base=ns(torch=ns(cuda=cuda),model_digest=lambda *args:"fixture-model")
        args=ns(output=dirpath);cfg=ns(eos_token_id=1)
        bundle=({},{"checkpoint_every_fixed_trial_updates":32},None,cfg,None,list(range(1,255)))
        with patch.dict(sys.modules,{"qrkd.training_io":stateio}),patch.object(mod,"restore_arm",init),patch.object(mod,"observed_step",step):
            first=None
            try:
                for arm,lam in zip(ARM,[0,4],strict=True):
                    end,first=mod.fit_arm(args,util,helper,base,None,obs,None,budget,{},bundle,row,arm,ns(relation_coefficient=lam),first,"fixture")
                    assert end["physical_suffix_attempts"]==129 and end["verified_amp_skips"]==2 and end["owned_suffix_targets"]==32779 and end["cumulative_step"]==254 and end["native_sparse_occurrences"]==(504 if lam else 0)
            except ValueError:
                if not always_skip: raise
            if always_skip:
                assert len(budget.log)==4 and len(set(budget.log))==1 and evaluations==[]
            else:
                assert restore_keys==evaluations==list(ARM) and budget.attempts==258 and budget.eval_attempted==236160
        return {"physical":budget.attempts,"endpoints":len(evaluations),"restored":restore_keys}
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as t:
        path=Path(t);(path/"success").mkdir();(path/"failure").mkdir()
        passing=replay(path/"success");failed=replay(path/"failure",True)
    return {"source":ref,"native_suffix_sha256":hashlib.sha256(real).hexdigest(),"suffix_witness":WIT,
            "all_reconstructed_plan_hashes":127,"all_reconstructed_relation_hashes":127,
            "empty_native_B1_global_step":164,"two_arms_with_two_skips_each":passing,
            "four_skips_same_logical_cursor":failed,
            "scope":"Driver bookkeeping exercised with injected fits. No GPU or student forwards; actual restore, AMP and cost require native attestations."}

if __name__=="__main__":
    Path(sys.argv[3]).write_bytes((json.dumps(verify(sys.argv[1],Path(sys.argv[2])),indent=2)+"\n").encode())
