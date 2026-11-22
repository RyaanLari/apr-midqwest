"""Independent score and complete raw-input differential replay using complex perturbations."""
import argparse
from io import BytesIO
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[3]
REF = "5dceda7897ba8184ce0c017b7c971f4ba79e8b25"
IND = "workstreams/classical_baselines/language_alt/evidence.json"
EDGES = [(0,1),(1,2),(0,1),(2,3)]
I,J = np.array(EDGES,dtype=np.int64).T
LAMBDA = .025
RHO = .5
CASES = ("initialization-104729","ordinary_kd-step127-104729","ordinary_kd-step127-104759")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def archive(raw):
    idx = subprocess.check_output(["git","show",REF+":"+IND],cwd=ROOT)
    meta = json.loads(idx)
    files = {**meta["raw_files"], "manifest.json":meta["manifest"]}
    for name, rec in files.items():
        content = (raw/name).read_bytes()
        assert len(content)==rec["bytes"] and sha(content)==rec["sha256"],name
    manifest = json.loads((raw/"manifest.json").read_bytes())
    assert manifest["training"]==manifest["dev_or_holdout"]==manifest["gpu"]==0
    return {"producer":REF,"index_sha256":sha(idx),"verified_file_digests":{k:v["sha256"] for k,v in files.items()}}


def dataset(raw,name):
    report = json.loads((raw/(name+".json")).read_bytes())
    with np.load(raw/(name+".npz"),allow_pickle=False) as z:
        rows = [z[k].copy() for k in ("student","teacher")]
    assert rows[0].shape==(4,384) and rows[1].shape==(4,768)
    for k,x in zip(("student","teacher"),rows):
        assert sha(x.tobytes())==report["fit_feature_sha256"][k]
    assert report["pairs"]==[list(e) for e in EDGES]
    keys = report["key_order"]
    assert all(k["document_id"].startswith("wikitext2:train:") and k["sample_id"]==keys[0]["sample_id"] for k in keys)
    assert len({k["offset"] for k in keys})==4
    return [x.astype(np.float64) for x in rows],report


def adapter(h):
    b = h//32
    assert h%32==0
    coords = np.arange(h)
    return (coords[:,None]//b%4 == np.arange(4)[None,:]).astype(np.float64)/(b*np.sqrt(32))


def scores(raw, A, gaussian):
    theta = raw @ A
    a,b = theta[...,I,:],theta[...,J,:]
    if gaussian:
        return np.exp(-((a-b)**2).sum(axis=-1)/4)
    # Tensor product of local individual-state overlaps rather than evaluating cos(delta).
    overlap = np.cos(a/2)*np.cos(b/2) + np.sin(a/2)*np.sin(b/2)
    return np.prod(overlap,axis=-1)**2


def differentiate(rows, functional):
    shape=rows.shape
    flat=rows.ravel()
    out=np.empty(flat.size)
    for first in range(0, flat.size,32):
        ids=np.arange(first,min(flat.size,first+32))
        batch=np.broadcast_to(flat,(len(ids),flat.size)).astype(np.complex128)
        batch[np.arange(len(ids)),ids] += 1j*1e-20
        out[ids]=np.imag(functional(batch.reshape((-1,)+shape)))/1e-20
    return out.reshape(shape)


def compare(a,b):
    norm=np.linalg.norm(a)
    return {"reference_norm":float(norm),"candidate_norm":float(np.linalg.norm(b)),
            "relative_difference":float(np.linalg.norm(a-b)/norm),
            "cosine":float(np.vdot(a,b)/(norm*np.linalg.norm(b)))}


def check_stats(ours, theirs):
    for k,v in (("reference_norm","reference_l2"),("candidate_norm","candidate_l2"),
                ("relative_difference","relative_difference_l2"),("cosine","cosine")):
        assert np.isclose(ours[k],theirs[v],rtol=3e-9,atol=1e-15),(k,ours[k],theirs[v])


def run_case(raw,name):
    (s,t),report=dataset(raw,name)
    As,At=adapter(s.shape[1]),adapter(t.shape[1])
    measured=report["metrics"]
    roles={}
    weight=np.linspace(-.7,.9,len(EDGES))
    upper_gap=[]
    for role,x,A in (("student",s,As),("teacher",t,At)):
        r,g=[scores(x,A,k) for k in (False,True)]
        d=(x@A)[I]-(x@A)[J]
        rho=float(np.max(abs(d)))
        assert rho<=RHO
        Q=(d**4).sum(1)/96
        c=1/math.cos(RHO/2)**4
        lo=-g*np.expm1(-Q)
        hi=-g*np.expm1(-c*Q)
        gap=g-r
        assert np.all((lo-2e-14<=gap)&(gap<=hi+2e-14))
        grad_g=-g[:,None]*d/2
        grad_r=-r[:,None]*np.tan(d/2)
        grad_bound=r[:,None]*c*abs(d)**3/24+abs(d)*hi[:,None]/2
        assert np.all(abs(grad_r-grad_g)<=grad_bound+2e-14)
        upper_gap.append(hi)
        reported=measured["per_role"][role]
        assert np.max(abs(r-reported["r1_scores"]))<2e-14 and np.max(abs(g-reported["gaussian_scores"]))<2e-14
        signed=[differentiate(x,lambda z,m=m:scores(z,A,m)@weight) for m in (False,True)]
        signed_summary=compare(*signed)
        check_stats(signed_summary,reported["signed_score_raw_vjp"])
        roles[role]=dict(max_raw_angle=rho,max_value_error=float(gap.max()),max_value_bound=float(hi.max()),
                         max_pooled_derivative_error=float(abs(grad_r-grad_g).max()),
                         max_pooled_derivative_bound=float(grad_bound.max()),signed_raw_score_vjp=signed_summary)
        if role=="student":
            pooled_grad_bound=grad_bound
            exact_student,radial_student,dG=r,g,grad_g
        else:
            exact_teacher,radial_teacher=r,g
    # Delta-one Huber on real fidelity residuals is quadratic. Extend this active branch analytically
    # for complex-step differentiation. This explicitly excludes any teacher derivative from training.
    def losses(z,radial):
        y=radial_teacher if radial else exact_teacher
        return LAMBDA*np.mean((scores(z,As,radial)-y)**2,axis=-1)/2
    gr,gg=[differentiate(s,lambda z,m=m:losses(z,m)) for m in (False,True)]
    stats=compare(gr,gg)
    check_stats(stats,measured["weighted_full_raw_student_gradient"])
    lr,lg=float(losses(s,False)),float(losses(s,True))
    published=measured["ordered_loss_terms"]
    assert abs(lr-published["reference_huber"])<1e-14 and abs(lg-published["candidate_huber"])<1e-14
    # Both value gaps are nonnegative, so the absolute change in a residual is bounded by max(gap_s,gap_t).
    error_per_edge=(np.maximum(*upper_gap)[:,None]*abs(dG)+abs(exact_student-exact_teacher)[:,None]*pooled_grad_bound)
    row_bound=np.zeros((4,4))
    for (i,j),v in zip(EDGES,error_per_edge):
        row_bound[i]+=v
        row_bound[j]+=v
    raw_bound=LAMBDA/len(EDGES)*row_bound@As.T
    assert np.all(abs(gr-gg)<=raw_bound+2e-16)
    assert max(role["max_value_error"] for role in roles.values())<.002 and stats["relative_difference"]<.05 and stats["cosine"]>.995
    return dict(semantic_window=report["key_order"][0]["sample_id"],roles=roles,weighted_loss=[lr,lg],
                weighted_raw_vjp=stats,weighted_raw_gradient_difference_l2=float(np.linalg.norm(gr-gg)),
                analytic_l2_difference_upper_bound=float(np.linalg.norm(raw_bound)),student_coordinates=gr.size,
                signed_student_and_teacher_coordinate_count=s.size+t.size,source_feature_sha256=report["fit_feature_sha256"])


def witnesses():
    def eval_d(d):
        return (math.prod(math.cos(x/2)**2 for x in d),math.exp(-sum(x*x for x in d)/4))
    r0,g0=eval_d([0]*4)
    rp,gp=eval_d([2*math.pi,0,0,0])
    ra,ga=eval_d([1.25,0,0,0])
    rb,gb=eval_d([1.25/math.sqrt(2)]*2+[0,0])
    assert abs(r0-rp)<1e-15 and abs(g0-gp)>.999
    assert abs(ga-gb)<1e-15 and abs(ra-rb)>.009
    edge_r,edge_g=eval_d([RHO]*4)
    assert edge_g-edge_r>.002
    return {"four_at_cutoff":[edge_r,edge_g],"zero":[r0,g0],"one_period":[rp,gp],"same_radius_axis":[ra,ga],"same_radius_spread":[rb,gb]}


def compose_receipt(raw):
    rec=json.loads((raw/"ordinary_kd-step127-104729.json").read_bytes())["source"]["parameter_composition"]
    rows=list(rec["per_parameter_tensor"].values())
    a=math.sqrt(math.fsum(x["reference_l2"]**2 for x in rows))
    b=math.sqrt(math.fsum(x["candidate_l2"]**2 for x in rows))
    diff=math.sqrt(math.fsum(x["difference_l2"]**2 for x in rows))/a
    cos=math.fsum(x["signed_dot"] for x in rows)/(a*b)
    assert len(rows)==rec["tensors"]==76 and abs(diff-rec["relative_difference_l2"])<1e-12 and abs(cos-rec["cosine"])<1e-12
    return dict(reference_norm=a,candidate_norm=b,relative_difference=diff,cosine=cos,aggregated_tensor_receipts=len(rows),
                independent_model_backward=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("raw",type=Path)
    args=parser.parse_args()
    psutil.Process().cpu_affinity([1])
    result=dict(accession=archive(args.raw),cases={n:run_case(args.raw,n) for n in CASES},
                out_of_domain=witnesses(),reported_parameter_composition=compose_receipt(args.raw),
                cpu_affinity=psutil.Process().cpu_affinity(),model_calls=0,optimizer_updates=0)
    print(json.dumps(result,indent=2,sort_keys=True))
