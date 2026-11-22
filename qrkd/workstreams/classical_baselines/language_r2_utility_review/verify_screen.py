"""Check sealed fit-only R2 direction-screen receipt without model or outcome access."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OBSERVATION = "6e1b305826d86846ace31a4ba2c6a6d9de17db97"
OBSERVED_SHA = "afa0b6ba1d8788d42be20423a1dd0fd1767b8916819058935b16bd76a46709bc"
EXECUTION = "b72ebb7c4bbba422e79ef14ae6f133b38f56be9a"
REGISTRATION = "f4155a1563bedb80f36bff3def872eb11e05d335"
IDS = {
    "init": None,
    "ordinary_kd": "bc54aad8c7076d67648c0b9a5e06dddf4dcb304ebbcbd54d81d2c8f337a4d8b1",
    "trig_r1": "7b3b43538d3bd66033761e373404d814604b40639558fd64bdb5d015f681cbef",
}
PAIR_TAPE = [1,42,85,126]
NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"


def blob(commit,path):
    return subprocess.check_output(["git","show",f"{commit}:{path}"],cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def similar(a,b):
    assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15), (a,b)


def signed_raw_cos(a,b):
    aa,bb = ([x for row in m for x in row] for m in (a,b))
    av,bv = (math.hypot(*v) for v in (aa,bb))
    assert av > 0 and bv > 0
    return math.fsum(x*y for x,y in zip(aa,bb,strict=True))/(av*bv)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    source=blob(OBSERVATION,"workstreams/tensor_networks/language_circuit_fit/observed.json")
    assert sha(source)==OBSERVED_SHA
    r=json.loads(source)
    assert r["source_commit"]==EXECUTION and r["native"]==NATIVE
    assert r["seed"]==104729 and r["owned_targets"]==319 and r["optimizer_updates"]==r["development_scores"]==0
    assert r["initialization_sha256"]=="c37f1f7dcb4958986f47ca58d9ac64b0b05e5b42990a5fbc1ecdfa60563cdd5d"
    assert r["disk_checkpoints_sha256"]==IDS and set(r["states"])==set(IDS)
    assert r["tape"]=="d1aa7aa48c27d5069a8e93afee940cfaf2c6941166e95bd856e8ca57ab910d6e"
    same_doc = {row["document_id"] for row in r["windows"]}
    assert same_doc=={"wikitext2:train:row22064"}
    assert [(row["start"],row["end"],row["first_owned"]) for row in r["windows"]]==[(0,128,1),(64,192,128),(128,256,192),(192,320,256)]
    assert sum(row["end"]-row["first_owned"] for row in r["windows"])==319
    for path,hash_ in r["native_files_sha256"].items():
        assert sha(blob(NATIVE,path))==hash_, path
    results={}
    masks=set()
    for k in IDS:
        full=r["states"][k]
        masks.add(tuple(full["mask_id_hashes"]))
        lay=tuple(full["layers"].values())
        w=full["whole"]
        n1,n2=[math.sqrt(math.fsum(x[field]**2 for x in lay)) for field in ("norm_r1","norm_r2")]
        dot=math.fsum(x["dot_r1_r2"] for x in lay)
        cos=dot/(n1*n2)
        for u,v in ((n1,w["norm_r1"]),(n2,w["norm_r2"]),(dot,w["dot_r1_r2"]),(cos,w["cos_r1_r2"])):
            similar(u,v)
        assert math.isfinite(cos) and all(math.isfinite(n) and n>0 for n in (n1,n2))
        one,two=(full["relations"][str(i)] for i in (1,2))
        for cell in (one,two):
            assert cell["teacher_derivative_absent"] and math.isfinite(cell["raw_norm"]) and cell["raw_norm"]>0
            assert cell["dense_transfer_score_err"]<=3e-6
            assert max(cell["dense_transfer_vjp_err"],cell["native_vjp_err"])<=3e-7
            for key in ("student_scores","teacher_scores"):
                assert len(cell[key])==4 and cell[key][0]==cell[key][2]
                assert all(-3e-6<=v<=1+3e-6 for v in cell[key])
            assert len(cell["raw_signed_values"])==4 and {len(row) for row in cell["raw_signed_values"]}=={384}
        raw_cos=signed_raw_cos(one["raw_signed_values"],two["raw_signed_values"])
        similar(raw_cos,full["raw_r1_r2_cos"])
        results[k]={"full_r1_gradient_l2":n1,"full_r2_gradient_l2":n2,"full_r1_r2_dot":dot,
                    "full_parameter_cosine":cos,"raw_feature_cosine":raw_cos,
                    "orthogonal_fraction_r2":math.sqrt(max(0,1-cos*cos)),
                    "r2_max_dense_transfer_score_error":two["dense_transfer_score_err"],
                    "r2_max_dense_transfer_or_native_raw_huber_gradient_error":
                        max(two["dense_transfer_vjp_err"],two["native_vjp_err"])}
    assert len(masks)==1
    decision=statistics.median(x["full_parameter_cosine"] for x in results.values())
    similar(decision,r["pilot_screen"]["median_cosine"])
    assert r["pilot_screen"]["cutoff"]==.95 and (decision<=.95)==r["pilot_screen"]["pass"]
    proof={"preregistered":REGISTRATION,"observed_commit":OBSERVATION,"observed_sha256":OBSERVED_SHA,
           "execution":EXECUTION,"producer_started":r["start_utc"],"native_hashes_verified":len(r["native_files_sha256"]),
           "zero_training_updates":True,"owner_matched_fit_only":True,"cases":results,
           "median_cosine":decision,"eligibility_cutoff_inclusive":.95,"eligible":decision<=.95,
           "fit_active_target_counts":[row["end"]-row["first_owned"] for row in r["windows"]],
           "producer_ancillary":r["ancillary_rule"],"utility_outcome_available":False}
    a.output.write_bytes((json.dumps(proof,indent=2,allow_nan=False)+"\n").encode())
    print("Verified",len(results),"fit-only screen states; median",decision)


if __name__=="__main__":
    main()
