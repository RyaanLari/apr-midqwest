"""Exact finite checks of what matching within-model relations implies."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction as Q
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def dot(a, b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def sqdist(a,b):
    return sum((x-y)**2 for x,y in zip(a,b,strict=True))


def table(points, rule):
    return [[rule(a,b) for b in points] for a in points]


def frobenius2(a,b):
    return sum(sqdist(x,y) for x,y in zip(a,b,strict=True))


def multiply(a,b):
    return [[dot(row, col) for col in zip(*b)] for row in a]


def tr(a):
    return sum(row[i] for i,row in enumerate(a))


def run_checks():
    results = {}
    e0,e1 = (1,0),(0,1)
    t,s = [e0,e1],[e1,e0]
    kt,ks = (table(xs,lambda a,b:dot(a,b)**2) for xs in (t,s))
    err = frobenius2(kt,ks)
    cross = [dot(a,b)**2 for a,b in zip(t,s)]
    features = sum(sqdist(a,b) for a,b in zip(t,s))//2
    outputs = Q(sum((a[0]-b[0])**2 for a,b in zip(t,s)),2)
    assert (kt,ks,cross,err,features,outputs)==([[1,0],[0,1]],[[1,0],[0,1]],[0,0],0,2,1)
    results["orthogonal_swap"] = dict(within_teacher=kt,within_student=ks,cross_fidelities=cross,
        squared_relation_error=err,point_feature_mse=features,shared_readout_mse=outputs)
    cardinal=[(1,0),(0,1),(-1,0),(0,-1)]
    rot=[(-y,x) for x,y in cardinal]
    shift=[(x+3,y+4) for x,y in cardinal]
    for alt,expected in [(rot,2),(shift,25)]:
        assert table(cardinal,sqdist)==table(alt,sqdist)
        assert sum(sqdist(u,v) for u,v in zip(cardinal,alt))==4*expected
    results["distance"] = dict(centered_rotation_feature_mse=2,translation_feature_mse=25,
                                pair_distance_error_both=0)

    # All matrices are twice rank-one projectors. Products use Gaussian integers
    # of magnitude < 32 exactly representable here; divide reported traces by 2^m.
    z=[[2,0],[0,0]]
    plus=[[1,1],[1,1]]
    yplus=[[1,-1j],[1j,1]]
    triple=[z,plus,yplus]
    mirror=[[[complex(v).conjugate() for v in row] for row in m] for m in triple]
    gram=lambda seq: table(seq,lambda a,b: Q(int(tr(multiply(a,b)).real),4))
    gram_t,gram_s=gram(triple),gram(mirror)
    tr3=lambda seq: tr(multiply(multiply(seq[0],seq[1]),seq[2]))/8
    ta,tb=tr3(triple),tr3(mirror)
    assert gram_t==gram_s and ta==.25+.25j and tb==.25-.25j
    results["antiunitary"] = dict(fidelity_gram=gram_t,
        cyclic_teacher=["1/4","1/4"],cyclic_student=["1/4","-1/4"])

    collapsed=table([e0,e0],lambda a,b:dot(a,b)**2)
    assert frobenius2(kt,collapsed)==2
    assert all(kt[i][i]==collapsed[i][i] for i in range(2))
    # Distinct pure states |00> and |01>, traced over the second wire.
    two_wire=[(1,0,0,0),(0,1,0,0)]
    def reduced(state):
        return [[sum(state[2*i+k]*state[2*j+k] for k in range(2))
                 for j in range(2)] for i in range(2)]
    reduced_gram=table([reduced(v) for v in two_wire],lambda a,b:tr(multiply(a,b)))
    assert reduced_gram==collapsed
    results["collapse"] = dict(full_fidelity_gap_squared=2,diagonal_only_gap_squared=0,
        reduced_first_wire_gram=reduced_gram,full_distinct_gram=kt)
    same=[(1,),(-1,)]
    different_head_mse=Q(sum((h[0]-(-h[0]))**2 for h in same),2)
    pop_mse=Q((0-0)**2+(1-0)**2,2)
    assert (different_head_mse,pop_mse)==(4,Q(1,2))
    results["readout_and_population"] = dict(own_lipschitz_constants=[1,1],
        shared_features_different_head_mse=different_head_mse,empirical_mse=0,
        unseen_mass="1/2",population_mse=pop_mse)

    anchors=[e0,e0,e1]
    displacement=(1,-1)
    anchor_error=sum(dot(a,displacement)**2 for a in anchors)
    assert anchor_error==3 and dot(displacement,displacement)==2
    psi=(Q(3,5),Q(4,5))
    f=dot(e0,psi)**2
    trace_distance=Q(4,5)
    assert trace_distance**2==1-f
    delta_z=abs(1-(psi[0]**2-psi[1]**2))
    assert delta_z==Q(32,25) and delta_z<=2*trace_distance
    kt0,ks0,ktp,ksp=Q(1,2),Q(3,4),Q(9,16),Q(11,16)
    noise=Q(1,16)
    assert max(abs(kt0-ktp),abs(ks0-ksp))<=noise
    assert abs(kt0-ks0)==abs(ktp-ksp)+2*noise==Q(1,4)
    results["positive_bounds"] = dict(anchor_frame_min_eigenvalue=1,
        anchored_squared_feature_error=2,anchor_measurement_squared_error=anchor_error,
        cross_fidelity=f,trace_distance=trace_distance,pauli_z_expectation_gap=delta_z,
        original_relation_error=Q(1,4),projected_relation_error=Q(1,8),projection_epsilon=noise)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    dest=parser.parse_args().out
    dest.mkdir(exist_ok=True,parents=True)
    if any(dest.iterdir()):
        raise SystemExit("Use an empty evidence directory")
    started=datetime.now(timezone.utc)
    start=time.perf_counter()
    cpu=time.process_time()
    result=run_checks()
    cpu=time.process_time()-cpu
    wall=time.perf_counter()-start
    metadata=dict(task_id="THEORY-001",question_ids=["B05"],protocol="THEORY-001-T1",
        run_id=dest.name,code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        status_before_evidence=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).splitlines(),
        start_utc=started.isoformat(),end_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,
        platform=platform.platform(),pid=os.getpid(),test_cpu_seconds=cpu,test_wall_seconds=wall,
        precision="rational and small Gaussian integers",seeds=[],device="single CPU thread",
        evidence="analytical audit and deterministic finite checks",exit_status=0)
    for name, values in [("results.json",result),("run.json",metadata)]:
        (dest/name).write_bytes((json.dumps(values,indent=2,sort_keys=True,default=str)+"\n").encode())
    print(json.dumps(result,sort_keys=True,default=str))


if __name__ == "__main__":
    main()
