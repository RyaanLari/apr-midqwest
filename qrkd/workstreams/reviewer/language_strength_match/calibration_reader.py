"""Recompute all four returned calibration energies and CPU geometry cross-checks."""
import hashlib
import json
import math
from pathlib import Path
import subprocess


def git(path):
    return subprocess.check_output(["git","show",path])


def check_cpu(path):
    data=json.loads(path.read_bytes())
    prior=json.loads(git("08825b4:workstreams/tensor_networks/language_coverage_review/strength.json"))["fit_only"]["same_batch_effective_strength"]
    old=json.loads(git("69062190094cd35c8336c001439461789457e437:workstreams/reviewer/language_minilm/calibration.json"))["calibration"]
    src=hashlib.sha256((path.parent/"cpu_oracle.py").read_bytes()).hexdigest()
    for j,a in enumerate(data["anchors"]):
        persisted=json.loads((path.parent/"anchor_receipts"/f"anchor-{j}.json").read_bytes())
        assert a["anchor"]==j and persisted["anchor"]==a and persisted["source_sha256"]==src
        assert len(a["unique_parameter_grams_upper"])==76
        vals=[math.fsum(v[i] for v in a["unique_parameter_grams_upper"].values()) for i in range(6)]
        nn=[math.sqrt(vals[i]) for i in (0,3,5)]
        assert nn==a["norms_ordinary_sparse_covered"]
        assert math.isclose(nn[1]*4,old[j]["r1_times_four_param_l2"],rel_tol=1e-4)
        if j==0:
            for actual,key in zip([nn[0],nn[1]*4,nn[2]*4],["ordinary_kd_norm","sparse_lambda4_relation_norm","covered_lambda4_relation_norm"]):
                assert math.isclose(actual,prior[key],rel_tol=1e-4)
            for actual,key in zip(a["cosines_ordinary_sparse__ordinary_covered__sparse_covered"],["sparse_kd_cos","covered_kd_cos","covered_sparse_cos"]):
                assert abs(actual-prior[key])<1e-4
    return data


def check_device(cpu,record):
    expected=[319,256,256,256]
    originals=[a["norms_ordinary_sparse_covered"] for a in cpu["anchors"]]
    energies=[[],[]]
    analyses=[]
    for j,(a,local) in enumerate(zip(record["anchors"],cpu["anchors"],strict=True)):
        assert a["anchor_index"]==j and a["owned_targets"]==expected[j]
        assert len(a["ordered_windows"])==len(a["rows"])==4 and a["edge_occurrences"]==16
        for x,y,z in zip(a["ordered_windows"],a["rows"],local["rows"],strict=True):
            assert x["document_id"]==z["doc"] and x["start"]==z["start"] and x["input_token_ids_sha256"]==z["input_sha256"]
            assert y["positions"]==z["positions"] and y["ordered_pairs"]==z["edges"] and y["owned"]==z["owned"]
            assert y["count"]==len(z["edges"])==4 and y["raw_mean_huber"]>=0
        assert isinstance(a["sparse_sq"],(int,float)) and isinstance(a["covered_sq"],(int,float))
        vals=[a[k] for k in ("ordinary_sq","sparse_sq","covered_sq")]
        assert all(math.isfinite(x) and x>0 for x in vals)
        n=[math.sqrt(x) for x in vals]
        for x,k in zip(n,("ordinary_l2","sparse_l2","covered_l2")):
            assert math.isclose(x,a[k],rel_tol=1e-12)
        for x,y,k in ((0,1,"ordinary_sparse"),(0,2,"ordinary_covered"),(1,2,"sparse_covered")):
            cs=a["dot_"+k]/(n[x]*n[y])
            assert math.isclose(cs,a["cos_"+k],rel_tol=1e-12,abs_tol=1e-15) and abs(cs)<=1+1e-12
        energies[0].append(n[1]);energies[1].append(n[2])
        analyses.append({"anchor":j,"device_norms":n,"cpu_norms":originals[j],
                         "sparse_covered_cosine":a["cos_sparse_covered"],
                         "device_over_cpu_norm_ratios":[x/y for x,y in zip(n,originals[j],strict=True)]})
    lam=4*math.hypot(*energies[1])/math.hypot(*energies[0])
    assert math.isclose(lam,record["lambda_sparse"],rel_tol=1e-12)
    assert abs(record["lambda_sparse"]*math.hypot(*energies[0])/(4*math.hypot(*energies[1]))-1)<=.01
    assert record["optimizer_updates"]==record["development_scores"]==0
    assert record["initialization_sha256"]==cpu["init_sha256"] and record["fit_tape_sha256"]==cpu["fit_schedule"]
    assert record["device"].startswith("cuda") and record["student_dtype"]=="torch.float32" and record["teacher_dtype"]=="torch.float16"
    assert record["native_forward_autocast"] and record["isolated_numerical_scale"]==65536.
    return {"joint_sparse_lambda":lam,"cpu_crosscheck_lambda":cpu["calibrated_cpu_coefficient"],
            "admitted":.05<=record["lambda_sparse"]<=3.2,"anchors":analyses}
