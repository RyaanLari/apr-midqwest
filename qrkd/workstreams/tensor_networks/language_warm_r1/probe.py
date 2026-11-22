"""Score-free warm-gradient packet, using an existing native checkout and fit-only input files."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import time

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import psutil

SOURCES={
    "scripts/run_comparative_language.py": "bd92dd15286f8daa10e98b61cd5c55be43376da3ff232cb381d945ac45bc015a",
    "scripts/run_language_distillation.py": "c64496c11c819677c8caaec4c41ecd9d78e4aca8003f3382cd81e75383281358",
    "src/qrkd/comparative_language_train.py": "81f0cb1246181a27c1251de68b17c05659e607dc6b8b6f449e9135e6c52d538f",
    "src/qrkd/comparative_language.py": "2c99de7bd447d8d28357e5f769b5816dff2890c2a638780791f8cfad66cb91ab",
    "src/qrkd/features.py": "b7968a528473ad0cdf099995eb424eb3fd5d347ecce320edda6e7ae4b764fef8",
    "src/qrkd/comparative_relations.py": "908517ae692edc2aa1121ee6e1468a657219ef20c04b557e5c798224d1715c31",
    "src/qrkd/baselines.py": "2e176851df56d0f915371e22fb16cf4e537d2adf70913e694b949a169e8e5006",
    "src/qrkd/language_training.py": "5a8ce2e647eab6437dc65eee9b256b09c2d36f3976188eaa065e03b0521f7c51",
    "src/qrkd/training.py": "2d42ce4495ac5f86ea0034c10627217b3886cd02cacfb13b2505823cbabe4ee8",
    "src/qrkd/comparative_design.py": "55e1242316eea4e4b9d170517aa48ce2be898030bfe15aea52782c1668599004",
    "configs/experiments/base002_registration.json": "848c511cf41cc6a97d52072f83ae3c1046a2f190eda4f7f63997035d327cf759"
}
FIT="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
TOKENIZER="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
ARCHIVE="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
MODEL="d96ffdae1e4da1803ec30c8a179c94cc31029419b05793408224056426b21e20"
INIT="d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
EXECUTION="fb889aae0f6254fdfcded77909b013009bca00ba83c53bf5aa3c523b0f7c5dff"
PREFIX="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
SUFFIX="cd667c739ca09a9766e33b3a926a05ac6d65dd4a4fe11607f07fc43198042a4b"
TAPE="686e742c076dc2e83a90c3bf9f7d757372d88f03c0fd40a6dcbc51995e12b23f"
FIRST="7a3de87fee9188d6fe1a2140fb8bf4eafb2f3ea21f600bfaf10176ff630cfaa9"
CAP=5905580032


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def write(path,data):
    path.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def native_sources(root):
    for f,h in SOURCES.items():
        need(sha256((root/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==h,f"Wrong native source {f}")
    sys.path[:0]=[str(root/"scripts"),str(root/"src")]
    import run_comparative_language as base
    from qrkd import comparative_language_train as native
    need(Path(base.__file__).resolve().is_relative_to(root) and Path(native.__file__).resolve().is_relative_to(root),"Wrong native import root")
    return base,native


def tape(base,args):
    from tokenizers import Tokenizer
    ledger=args.input_root/"proto001-wikitext-articles-v2"
    model=args.input_root/"spec002-gpt2-checkpoint-20261122T050508Z/model"
    need(digest(ledger/"wikitext2.train.jsonl")==FIT and digest(model/"tokenizer.json")==TOKENIZER,"Changed fit inputs")
    tokenizer=Tokenizer.from_file(str(model/"tokenizer.json"))
    docs,_,_=base.load_lane(ledger,"train",tokenizer,vocab=50257)
    reg=json.loads((args.native_root/"configs/experiments/base002_registration.json").read_bytes())
    plan=deepcopy(reg)
    plan["native_training"]["language"]["owned_train_token_floor"]=65755
    batches,frame=base.schedule_for(docs,plan,209837)
    registered=frame["scheduled_windows"]
    need((len(batches),frame["owned_tokens"],sum(w.owned for b in batches[:127] for w in b))==(254,65755,32976),"Wrong tape dose")
    need((base.digest(registered),base.digest(registered[:127]),base.digest(registered[127:]),
          base.digest(registered[127]))==(TAPE,PREFIX,SUFFIX,FIRST),"Changed continuation tape")
    subset=registered[127:131]
    return reg,model,batches[127:131],{"full_tape":TAPE,"prefix_sha256":PREFIX,"suffix_sha256":SUFFIX,
            "train_payload_sha256":FIT,"subset_sha256":base.digest(subset),"rows":subset,
            "batch_sha256":[base.digest(b) for b in subset],"owned":[sum(w.owned for w in b) for b in batches[127:131]]}


def bind_checkpoint(args,torch,base,student):
    checkpoint=args.checkpoint
    need(checkpoint.is_file() and checkpoint.stat().st_size==364172123 and digest(checkpoint)==ARCHIVE,"Wrong historical checkpoint file")
    state=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
    need((state["step"],state["owned"])==(127,32976),"Wrong checkpoint cursor")
    ident=state["identity"];trial=ident["trial"]
    need((ident["execution"],ident["arm"],ident["initialization_sha256"])==(EXECUTION,"ordinary_kd",INIT),"Wrong run identity")
    need((trial["family"],trial["slot"],trial["seed"],trial["temperature"],trial["beta"],trial["relation_coefficient"],trial["scale"])==
         ("ordinary_kd",3,209837,2,.5,0,1),"Wrong ordinary checkpoint arm")
    student.load_state_dict(state["student"],strict=True)
    need(base.model_digest(student)==MODEL,"Terminal student fingerprint changed")
    named=tuple(student.named_parameters())
    need(len(named)==76 and len({id(p) for _,p in named})==76 and sum(p.numel() for _,p in named)==30339456 and
         student.transformer.wte.weight is student.lm_head.weight,"Wrong unique native parameter set")
    opt=state["optimizer"]
    need(len(opt["param_groups"])==1 and len(opt["state"])==len(named),"Wrong AdamW group/state count")
    group=opt["param_groups"][0]
    need(group["params"]==list(range(len(named))) and (group["lr"],tuple(group["betas"]),group["eps"],group["weight_decay"])==
         (5e-5,(.9,.999),1e-8,.01) and not group.get("amsgrad") and not group.get("maximize"),"Wrong AdamW hyperparameters/parameter ordering")
    need(all(set(opt["state"][key])=={"step","exp_avg","exp_avg_sq"} and opt["state"][key]["step"].item()==127 and
             opt["state"][key]["exp_avg"].shape==p.shape for (name,p),key in zip(named,group["params"],strict=True)),
         "Incomplete moment roster or incorrect historical counters")
    amp=state["amp"];need(amp["scale"]==65536.,"Wrong historical AMP scale")
    rng={}
    for key in ("cpu_rng","cuda_rng"):
        v=state[key];need(v.device.type=="cpu" and v.dtype==torch.uint8 and v.numel()>0,"Missing saved RNG payload")
        rng[key]={"bytes":v.numel(),"sha256":sha256(v.numpy().tobytes()).hexdigest()}
    evidence={"archive_bytes":checkpoint.stat().st_size,"archive_sha256":ARCHIVE,"student_tensor_sha256":MODEL,
        "archive_inner_execution":EXECUTION,"seed":209837,"step":127,"owned":32976,"unique_parameter_tensors":len(named),
        "unique_parameter_elements":30339456,"state_slot_count":len(opt["state"]),"step_counter_range":[127,127],
        "optimizer_settings":{k:group[k] for k in ("lr","betas","eps","weight_decay")},"historical_AMP_scaler":amp,
        "saved_RNG":rng,"cpu_rng_restored_for_replay":True,"cuda_rng_digest_only":True}
    return state,named,group,evidence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-root",type=Path,required=True)
    p.add_argument("--input-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--spec-source",type=Path)
    p.add_argument("--mode",choices=("tape","probe"),required=True)
    p.add_argument("--cpu",type=int,required=True)
    args=p.parse_args()
    args.native_root=args.native_root.resolve()
    args.input_root=args.input_root.resolve()
    args.output=args.output.resolve()
    need(not args.output.is_relative_to(args.input_root) and not args.output.is_relative_to(args.native_root),
         "Output must be separate from all source inputs")
    if args.mode=="probe":
        need(args.checkpoint is not None and args.cpu in (0,2),"Real probe requires protected source path and granted one-core CPU0 or CPU2")
        args.checkpoint=args.checkpoint.resolve()
        need(not args.output.is_relative_to(args.checkpoint.parent),"Output must be outside source checkpoint directory")
    proc=psutil.Process()
    need(args.cpu in proc.cpu_affinity(),"CPU outside granted affinity")
    proc.cpu_affinity([args.cpu])
    args.output.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter()
    def guard():
        need(time.perf_counter()-t0<900 and proc.memory_info().rss<CAP,"Wall or working-set boundary")
    try:
        import torch
        from math_probe import gate,gradient_anchor,summarize
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        base,native=native_sources(args.native_root)
        reg,model,batches,record=tape(base,args)
        record.update(started_utc=utc(),torch=torch.__version__,pid=proc.pid,affinity=proc.cpu_affinity(),
                      source_files_sha256=SOURCES,model_forwards=0,platform=platform.platform())
        write(args.output/"tape.json",record)
        if args.mode=="tape":
            return
        guard()
        args.device="cpu"
        source=args.spec_source or args.input_root/"spec002-language-sources-20261122T045645Z"
        need(digest(model/"model.safetensors")=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707","Wrong teacher checkpoint")
        teacher,_,_,cfg,_=base.model_inputs(args,model,source,reg)
        student=base.initialized_student(reg["study_id"],209837,cfg,torch.device("cpu")).train()
        need(base.model_digest(student)==INIT and not teacher.training and all(not p.requires_grad for p in teacher.parameters()),
             "Wrong native architecture/teacher state")
        state,named,group,identity=bind_checkpoint(args,torch,base,student)
        teacher_hash=base.model_digest(teacher)
        identity.update(teacher_tensor_sha256_cpu_fp32=teacher_hash,rng_to_restore="cpu",cuda_initialized=torch.cuda.is_initialized())
        need(not identity["cuda_initialized"],"CUDA initialization prohibited")
        write(args.output/"checkpoint-identity.json",identity)
        spec=reg["native_training"]["language"]
        need((spec["logical_rows"],spec["microbatch_rows"],spec["n_qubits"],spec["dropout"],reg["losses"]["huber_delta"])==
             (4,1,4,0,1),"Changed native batch or relation settings")
        results=[]
        with torch.random.fork_rng(devices=[]):
            for i,b in enumerate(batches):
                torch.set_rng_state(state["cpu_rng"])
                ordinary,relation,metrics=gradient_anchor(native,teacher,student,b,spec,reg["losses"],cfg.eos_token_id,named,guard)
                row=summarize(named,ordinary,relation,state["optimizer"]["state"],group)
                row.update(anchor_index=127+i,scientific_step=128+i,frozen_model_step=127,observed_utc=utc(),
                           scope="cpu_fp32",batch_sha256=record["batch_sha256"][i],**metrics)
                del ordinary,relation
                write(args.output/f"anchor-{128+i}.json",row)
                results.append(row)
                guard()
        need(not torch.cuda.is_initialized() and all(p.grad is None for p in (*student.parameters(),*teacher.parameters())) and
             base.model_digest(student)==MODEL and base.model_digest(teacher)==teacher_hash and digest(args.checkpoint)==ARCHIVE,
             "Model role/source changed")
        final={"anchors":results,"eligibility":gate(results),"real_optimizer_steps":0,"development_scores":0,
               "device":"cpu","torch":torch.__version__,"finished_utc":utc(),"wall_s":time.perf_counter()-t0,
               "peak_working_set_bytes":getattr(proc.memory_info(),"peak_wset",None),"cpu_affinity":proc.cpu_affinity(),
               "source_checkpoint_sha256_after":ARCHIVE,"cuda_initialized":False}
        write(args.output/"result.json",final)
        print(json.dumps(final["eligibility"]),flush=True)
    except BaseException as e:
        write(args.output/"failure.json",{"utc":utc(),"class":type(e).__name__,"reason":str(e),"eligibility":"unassessable"})
        raise


if __name__=="__main__":
    main()
