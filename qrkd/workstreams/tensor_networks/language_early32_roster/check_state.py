"""Score-free one-thread native constructor/RNG validation with a tiny randomly initialized GPT-2."""
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for flag in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[flag]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0",USE_FLAX="0")
import psutil
import torch
from transformers import GPT2Config, GPT2LMHeadModel
import generate as g

HERE=g.HERE
NATIVE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
sys.path.insert(0,str(g.ROOT/"src"))
from qrkd.comparative_design import seed_for


def load_constructor():
    path="scripts/run_comparative_language.py"
    raw=g.git("show",NATIVE+":"+path)
    parsed=ast.parse(raw); func=next(x for x in parsed.body if isinstance(x,ast.FunctionDef) and x.name=="initialized_student")
    env={"torch":torch,"seed_for":seed_for,"GPT2LMHeadModel":GPT2LMHeadModel}
    exec(compile(ast.Module(body=[func],type_ignores=[]),path,"exec"),env)
    return env["initialized_student"],sha256(raw).hexdigest()


def raw_hash(t):
    return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    proc=psutil.Process()
    if 6 in proc.cpu_affinity():proc.cpu_affinity([6])
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    control=torch.get_rng_state().clone()
    ctor,ctor_sha=load_constructor()
    config=GPT2Config(n_embd=8,n_layer=1,n_head=1,vocab_size=23,n_positions=8,n_ctx=8)
    roster=json.loads((HERE/"roster.json").read_bytes()); actors=[];states=set();randoms=set()
    for row in roster["rows"]:
        seed=row["master_seed"]
        assert row["initialization_seed"]==seed_for("BASE-002-D1",seed,"initialization",0)
        assert row["dropout_seed"]==seed_for("BASE-002-D1",seed,"dropout",0)
        measurements=[]
        for arm in row["arm_order"]:
            with torch.random.fork_rng(devices=[]):
                before=torch.get_rng_state().clone()
                model=ctor("BASE-002-D1",seed,config,torch.device("cpu"))
                assert torch.equal(before,torch.get_rng_state())
                signed=[(n,list(t.shape),str(t.dtype),raw_hash(t)) for n,t in model.state_dict().items()]
                init=g.digest(signed)
                torch.manual_seed(row["dropout_seed"])
                rng=raw_hash(torch.get_rng_state());witness=raw_hash(torch.rand(32))
                count=sum(p.numel() for p in model.parameters())
                measurements.append((init,rng,witness,count))
        assert len(set(measurements))==1 and init not in states and rng not in randoms
        states.add(init);randoms.add(rng)
        actors.append({"master_seed":seed,"tiny_native_initialization_sha256":init,
                       "paired_cpu_dropout_rng_sha256":rng,"paired_32_uniform_draw_sha256":witness})
    assert torch.equal(control,torch.get_rng_state()) and not torch.cuda.is_initialized()
    print(json.dumps({"scope":"CPU seed/constructor witness on a tiny scratch GPT-2; runtime must attest actual study actor",
        "native_source":NATIVE,"native_constructor_file_sha256":ctor_sha,"torch":torch.__version__,
        "cpu_threads":torch.get_num_threads(),"affinity":proc.cpu_affinity(),"paired_scratch_actor_constructions":12,
        "unique_tiny_trainable_parameters":count,"full_study_actor_constructions":0,"model_forwards":0,"optimizer_updates":0,
        "protected_or_development_data_reads":0,"cuda_initialized":False,"rows":actors},indent=2))


if __name__=="__main__":main()
