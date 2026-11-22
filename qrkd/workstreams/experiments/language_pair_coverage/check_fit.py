"""Fit-only full-parameter source check for W2-COVER-R1."""

import hashlib
import math
import subprocess
from dataclasses import replace
from pathlib import Path

import pair_support


def fit_only_inputs(args,util,helper):
    base_root=args.base_root
    # Verify only the fixed source, tokenizer/model and training lane. No dev payload is opened here.
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=base_root,text=True).strip()
    dirty=subprocess.check_output(["git","status","--porcelain"],cwd=base_root)
    pair_support.need(head==helper.BASE and not dirty,"The native source must be the exact clean commit.")
    base,_,_,_,_,native=helper.load_native(base_root)
    runtime=helper.bind(args,base,None)
    args.device="cpu"
    reg=util.read(base_root/"configs/experiments/base002_registration.json")
    design=util.read(base_root/reg["design_path"])
    teacher,tokenizer,origin,cfg,device=base.model_inputs(
        args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg)
    fit_path=args.input_root/helper.LEDGER
    fit,_,receipt=base.load_lane(fit_path,"train",tokenizer,vocab=cfg.vocab_size)
    batches,tape,seeds=util.training_tape(fit,reg,127)
    pair_support.need(receipt["payload_sha256"]=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91" and
         base.digest(tape)=="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513" and
         sum(w.owned for b in batches for w in b)==32976, "The public fit tape differs.")
    kd=base.resolve_trial(design["trial_policy"],"trial","utility","ordinary_kd",3,util.SEED)
    native_r1=base.resolve_trial(design["trial_policy"],"trial","utility","trig_r1",0,util.SEED)
    student=base.initialized_student(reg["study_id"],util.SEED,cfg,device)
    pair_support.need(base.model_digest(student)==util.EXPECTED_INIT,"Wrong matched student initialization.")
    return base,native,runtime,reg,teacher,student,cfg,batches,seeds,kd,replace(native_r1,relation_coefficient=4),origin


class ObserveGradients:
    """Let the native scaler inspect full gradients with no parameter or optimizer state change."""
    def __init__(self, model):
        self.model=model
        self.calls=0

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.calls+=1


def grad_stats(torch, model):
    return {name:p.grad.detach() if p.grad is not None else None for name,p in model.named_parameters()}


def difference(torch,left,right):
    pair_support.need(left.keys()==right.keys(),"Student parameter rosters differ.")
    max_abs=0.0
    numerator,denominator=[],[]
    for name in left:
        u,v=left[name],right[name]
        pair_support.need((u is None)==(v is None),f"Gradient liveness disagrees at {name}.")
        if u is not None:
            delta=(u-v).double()
            max_abs=max(max_abs,float(delta.abs().max()))
            numerator.append(float(delta.norm())**2)
            denominator.append(float(v.double().norm())**2)
    return {"max_abs":max_abs,"relative_l2":math.sqrt(math.fsum(numerator)/math.fsum(denominator)),
            "live_parameter_tensors":len(denominator)}


def crop(window, count):
    pair_support.need(window.owned>=count>=1,"The real source fixture cannot supply that many cropped targets.")
    return replace(window,ids=window.ids[:window.first_target-window.start+count])


def explicit_loss(base,native,teacher,student,fixture,pad,spec,definitions,trial,expected_edges):
    """Reference sums every physical edge before normalizing. No patched objective calls."""
    torch=base.torch
    count=sum(len(r) for r in expected_edges)
    targets=sum(w.owned for w in fixture)
    amounts=[]
    term_values=[]
    student.zero_grad(set_to_none=True)
    for window,edges in zip(fixture,expected_edges,strict=True):
        ids,attention,owned=base.collate((window,),pad,torch.device("cpu"))
        hs=native._hidden(student,ids,attention)
        with torch.no_grad():
            ht=native._hidden(teacher,ids,attention)
        ce,kd=native.tiled_token_sums(student,teacher,hs,ht,ids,owned,tile=spec["head_tile_tokens"],
                                      temperature=2,kd=True)
        value=(ce/targets)*.5+(kd/targets)*.5
        if edges:
            sb,tb,keys=native._banks(hs,ht,window)
            pair_support.need(sb.keys==tb.keys and len(keys)>=max(j for i,j in edges)+1,
                              "The independently enumerated edge keys did not align.")
            s=native.relations.prepare_rows(sb.values,trial.scale)
            t=native.relations.prepare_rows(tb.values.detach(),trial.scale)
            pairs=torch.tensor(edges,dtype=torch.long)
            kernel=native.baselines.KernelSpec("trig_r1",n_qubits=4)
            sv=native.baselines.kernel_values(s,pairs,kernel)
            tv=native.baselines.kernel_values(t,pairs,kernel)
            individual=torch.nn.functional.huber_loss(sv,tv,reduction="none",delta=1)
            value=value+trial.relation_coefficient*individual.sum()/count
            term_values.extend(individual.detach().tolist())
        amounts.append(float(value.detach()))
        value.backward()
    return math.fsum(amounts),math.fsum(term_values)/count if count else 0,grad_stats(torch,student)


def fit_only_check(args,util,helper):
    base,native,runtime,reg,teacher,student,cfg,batches,seeds,kd,r1,origin=fit_only_inputs(args,util,helper)
    torch=base.torch
    spec,defs=reg["native_training"]["language"],reg["losses"]
    initial=base.model_digest(student)
    teacher_initial=base.model_digest(teacher)
    full_edges=((0,1),(1,2),(0,1),(2,3))
    clipped=tuple(crop(w,n) for w,n in zip(batches[0],(4,3,2,1),strict=True))
    fixtures=(("native_first_B4",batches[0],(full_edges,)*4),
              ("mixed_short_prefixes_B4",clipped,(full_edges,full_edges[:3],((0,1),(0,1)),())))
    checks=[]
    for name,fixture,edges in fixtures:
        torch.manual_seed(seeds["dropout"])
        reference,raw_expect,g0=explicit_loss(base,native,teacher,student,fixture,cfg.eos_token_id,spec,defs,r1,edges)
        observed=ObserveGradients(student)
        torch.manual_seed(seeds["dropout"])
        result=pair_support.train_update(native,teacher,student,observed,torch.amp.GradScaler("cuda",enabled=False),
                                         fixture,cfg.eos_token_id,spec,defs,r1,{})
        numerical=difference(torch,grad_stats(torch,student),g0)
        rows=result["relation"]["rows"]
        counts=[row["occurrence_count"] for row in rows]
        pair_support.need(observed.calls==1 and counts==[len(p) for p in edges] and
             all(tuple(row["pairs"])==expected for row,expected in zip(rows,edges,strict=True)) and
             abs(result["objective"]-reference)<=3e-6 and
             abs(result["relation"]["raw_pooled_mean_huber"]-raw_expect)<=3e-7 and
             numerical["max_abs"]<=3e-6 and numerical["relative_l2"]<=3e-6,
             f"Distributed physical-row objective/gradient parity failed at {name}: {numerical}")
        checks.append({"fixture":name,"occurrences_by_physical_row":counts,
                       "owned_by_physical_row":[w.owned for w in fixture],"owned_fit_targets":result["valid_targets"],
                       "objective_error":abs(result["objective"]-reference),
                       "pooled_relation_value_error":abs(result["relation"]["raw_pooled_mean_huber"]-raw_expect),
                       "full_parameter_gradient":numerical,"observed_rows":rows})
    torch.manual_seed(seeds["dropout"])
    native_kd=native.train_update(teacher,student,ObserveGradients(student),torch.amp.GradScaler("cuda",enabled=False),
                                  clipped,cfg.eos_token_id,spec,defs,kd,{})
    kd_grad=grad_stats(torch,student)
    torch.manual_seed(seeds["dropout"])
    wrapped_kd=pair_support.train_update(native,teacher,student,ObserveGradients(student),
             torch.amp.GradScaler("cuda",enabled=False),clipped,cfg.eos_token_id,spec,defs,kd,{})
    diff_zero=difference(torch,grad_stats(torch,student),kd_grad)
    pair_support.need(native_kd==wrapped_kd and diff_zero["max_abs"]==0 and diff_zero["relative_l2"]==0 and
                      base.model_digest(student)==initial and base.model_digest(teacher)==teacher_initial and
                      all(p.grad is None for p in teacher.parameters()) and not torch.cuda.is_initialized(),
                      "Zero weight, detached teacher, or no-mutation invariant failed.")
    return {"checks":checks,"lambda_zero_bitwise_native_scalar_receipt":True,"lambda_zero_gradients":diff_zero,
            "initialization_sha256":initial,"teacher_unchanged":True,"cpu_runtime":runtime,
            "source":origin,"optimizer_updates":0,"development_loaded":False,"development_scores":0,
            "read_only_gradient_callback":"native disabled scaler; ObserveGradients.step never applies weights or stores optimizer state"}
