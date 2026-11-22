"""Run frozen N1 exact noise, matched classical perturbations, and simulated calibration/shot experiments."""
import argparse
from datetime import datetime,timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import qiskit

from qrkd.device_noise import METHODS,SCENARIOS,N,compiler,gate_survival,witness
from .settings import SettingBank,oracle,summaries,grad_summary

ROOT=Path(__file__).resolve().parents[3]
PAIRS=list(combinations(range(4),2))
REPS=64


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def store(path,value):
    with path.open("x",encoding="utf8",newline="\n") as h:
        json.dump(value,h,allow_nan=False,indent=2,sort_keys=True)
        h.write("\n")


def rng_for(*keys):
    data=json.dumps([732061,*keys],separators=(",",":")).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(data).digest()[:16],"big"))


def dotest(method,layout,students,teachers,refs):
    start=time.perf_counter()
    global_read=METHODS[method][-1]=="return"
    bases=["return"] if global_read else ["X","Y","Z"]
    compiled={b:compiler(method,layout,b) for b in bases}
    count={b:comp[2] for b,comp in compiled.items()}
    bank=SettingBank(method,compiled).populate(students[:2],teachers[:2])
    measurements={k:len([t for t in bank.tags if t[0]==k]) for k in ("base","partner","shift","teacher")}
    cold=len(bank.tags)
    expected=2+4*bank.G if global_read else 6*(3+2*bank.G)
    assert cold==expected
    budgets={}
    for q in (256,2048):
        compiled_gates={}
        for name in ("sx","x","rz","cx"):
            compiled_gates[name]=q*sum(count[t[-1]]["counts"].get(name,0) for t in bank.tags)
        budgets[q]={"cold_shots":q*cold,"warm_shots":q*(cold-measurements["teacher"]),
                    "calibration_increment_settings":2,"calibration_increment_shots":16384,
                    "cold_primitive_applications":compiled_gates,
                    "packed_one_byte_outcomes_cold":q*cold}
    exact={}
    shots={}
    raw={}
    sv,tv,refg=refs
    for sc,(p1,p2,e) in SCENARIOS.items():
        scenario={}
        for mode in ("local","classical"):
            condition=sc,mode
            prob=bank.probabilities(condition)
            uncalibrated=np.zeros((1,N))
            s,t,g=bank.statistics(prob[None],uncalibrated)
            so,to,go=bank.statistics(prob[None],np.full((1,N),e))
            k_all=np.array([bank.pair(students[[i,j]],condition) for i,j in PAIRS])
            t_all=np.array([bank.pair(teachers[[i,j]],condition) for i,j in PAIRS])
            assert np.allclose([s[0],t[0]],[k_all[0],t_all[0]],rtol=0,atol=2e-13)
            bounds=[1-gate_survival(c,p1,p2)*(1-e)**N for c in count.values()]
            bound=min(1.,max(bounds)*(1 if global_read else 4))
            assert np.max(np.abs(np.r_[k_all-sv,t_all-tv])) <= bound+1e-11
            if sc=="ideal":
                assert np.max(np.abs(np.r_[k_all-sv,t_all-tv]))<1e-10
                assert np.max(abs(g[0]-refg))<1e-10
            if sc in ("ideal","stress"):
                def value(offset):
                    st=students[:2].copy()
                    st[0,0]+=offset
                    delta=bank.pair(st,condition)-t[0]
                    return .5*delta*delta if abs(delta)<=1 else abs(delta)-.5
                fd=(value(2e-5)-value(-2e-5))/4e-5
                fd_err=abs(g[0,0,0]-fd)
                assert fd_err<2e-8
            else:
                fd_err=None
            scenario[mode]={
                "student_kernel_six":k_all.tolist(),"teacher_kernel_six":t_all.tolist(),
                "rmse_student_six":float(np.sqrt(np.mean((k_all-sv)**2))),
                "rmse_teacher_six":float(np.sqrt(np.mean((t_all-tv)**2))),
                "max_abs_kernel_error_12":float(np.max(np.abs(np.r_[k_all-sv,t_all-tv]))),
                "worst_case_unmitigated_kernel_error_bound":bound,
                "pair0_student":float(s[0]),"pair0_teacher":float(t[0]),
                "pair0_true_assignment_mitigated_student":float(so[0]),"pair0_true_assignment_mitigated_teacher":float(to[0]),
                "raw_grad0":g[0].tolist(),"assignment_mitigated_grad0":go[0].tolist(),
                "grad0_l2_error":float(np.linalg.norm(g[0]-refg)),
                "grad0_mitigated_l2_error":float(np.linalg.norm(go[0]-refg)),
                "fd_raw_coordinate00_abs_error":fd_err,
                "linear_inversion_infinity_norm":float((1-2*e)**(-N)),
                "conservative_variance_scale_bound":float((1-2*e)**(-2*N))}
            for q in (256,2048):
                # Common seed across the matched process models. A draw is independent across settings.
                seed=rng_for(method,layout,sc,q,"data")
                samples=np.stack([seed.multinomial(q,p,size=REPS) for p in prob],axis=1)/q
                calibrate=rng_for(method,layout,sc,q,"cal")
                # Independent bit assignments in both all-zero and all-one calibration settings.
                counts=calibrate.binomial(8192,e,size=(2,REPS,N))
                est=counts.sum(0)/16384
                if np.any(est>=.5):
                    raise ValueError("Singular or reversed simulated calibration channel")
                name=f"{sc}.{mode}.{q}"
                shot_summary={"calibration_error_rate_minmax":[float(est.min()),float(est.max())]}
                outcome=[]
                for correction,cal in (("none",np.zeros_like(est)),("calibrated",est)):
                    ss,tt,gg=bank.statistics(samples,cal)
                    shot_summary[correction]={"student":summaries(ss,sv[0]),"teacher":summaries(tt,tv[0]),
                                              "gradient":grad_summary(gg,refg)}
                    outcome.append(np.column_stack([ss,tt,gg.reshape(REPS,-1)]))
                raw[name]=np.stack(outcome)
                shots[name]=shot_summary
        scenario["local_vs_classical_student_six_max_abs"]=float(np.max(abs(np.array(scenario["local"]["student_kernel_six"])
                                                                         -scenario["classical"]["student_kernel_six"])))
        exact[sc]=scenario
    return {"compilation":count,"settings":measurements,"shots_per_setting":budgets,
            "autograd_ideal_gradient_l2":float(np.linalg.norm(refg)),"exact":exact,"simulated_shots":shots,
            "wall_seconds":time.perf_counter()-start},raw


def main(out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    started=datetime.now(timezone.utc).isoformat()
    begin=time.perf_counter()
    cpu=time.process_time()
    seed=np.random.default_rng(732061)
    students=seed.normal(0,.8,(4,8))
    teachers=.65*students+seed.normal(0,.55,(4,8))
    store(out/"inputs.json",{"student":students.tolist(),"teacher":teachers.tolist(),"pairs":PAIRS,"anchor":PAIRS[0]})
    checks=witness()
    cases={}
    for method in METHODS:
        refs=oracle(students,teachers,method)
        assert np.linalg.norm(refs[-1])>1e-10
        for layout in ("complete","line"):
            name=f"{method}.{layout}"
            rows,samples=dotest(method,layout,students,teachers,refs)
            store(out/(name+".json"),rows)
            np.savez_compressed(out/(name+".npz"),**samples)
            cases[name]={k:rows[k] for k in ("compilation","settings","shots_per_setting","autograd_ideal_gradient_l2","wall_seconds")}
            print(name,round(rows["wall_seconds"],3),flush=True)
    tracked=["src/qrkd/device_noise.py","src/qrkd/dense.py","src/qrkd/extension_screen.py",
             "workstreams/reproduction/noise001/settings.py","workstreams/reproduction/noise001/run.py",
             "research/protocols/NOISE-001-N1.md","research/specifications/extensions/EXT-001-R1.json"]
    manifest={"utc_start":started,"utc_end":datetime.now(timezone.utc).isoformat(),
              "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              "dirty":subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).splitlines(),
              "source_sha256":{f:hash_file(ROOT/f) for f in tracked},"cases":cases,"analytic_witness":checks,
              "python":platform.python_version(),"qiskit":qiskit.__version__,"numpy":np.__version__,"torch":str(torch.__version__),
              "cpu_seconds":time.process_time()-cpu,"wall_seconds":time.perf_counter()-begin,
              "physical_shots":0,"gpu_seconds":0,"simulated_replicates_per_cell":REPS,"cold_calibration_shots":16384,
              "output_sha256":{f.name:hash_file(f) for f in out.iterdir()},"shot_array_layout":"[uncorrected/calibrated, replicate, student kernel/teacher kernel/16 student-feature gradients]"}
    store(out/"manifest.json",manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh_output",type=Path)
    main(p.parse_args().fresh_output)
