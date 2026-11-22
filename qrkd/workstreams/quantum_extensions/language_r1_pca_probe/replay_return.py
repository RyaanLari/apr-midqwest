"""Independently replay the held comparisons from returned bases and the compact authenticated hidden rows."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"language_r1_approx_review"))
import review
import numpy as np

C="a69940bce95e3c8dee7cd549c56710431d875689"
P="handoff/language-minilm-v1/peer/fit-only-alternative/selected-native-rows/"
REF="2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460"
CODE="4dc4d93ab7583c5b4e6160b5e40ff717bb916daa859941de2f54d9bb3afb14e1"
TOL=1e-10


def replay(basis_bytes,metrics_bytes,compact):
    g=json.loads(metrics_bytes)
    assert g["runner_sha256"]==CODE and g["optimizer_updates"]==g["model_forwards"]==0 and not g["torch_cuda_initialized"]
    assert g["logical_cpu"]==8 and list(g["fit_ids"])==[10,52,94] and list(g["held_ids"])==[34,73,115]
    assert g["fitting"]["unique_owned_keys"]==749 and review.sha(basis_bytes)==g["fitting"]["basis_file_sha256"]
    assert review.sha(compact)==REF
    rows=np.load(BytesIO(compact),allow_pickle=False)
    bases=np.load(BytesIO(basis_bytes),allow_pickle=False)
    maxima={"score":0.,"gradient_l2":0.,"signed_gradient_projection":0.,"energy":0.,"cosine":0.}
    results={}
    counter={"student":0,"teacher":0,"response":0}
    tails={"student":0,"teacher":0}
    for n in g["held_ids"]:
        item=g["held"][str(n)]
        assert item["identity"]["excluded_edge_occurrences"]==item["identity"]["all_B4_overlapping_occurrences"]==[]
        assert item["identity"]["fitting_article_overlap"]==[]
        angles={}
        held_raw={}
        scores={}
        functions={}
        for role,width in (("student",384),("teacher",768)):
            x=rows[f"fit-{n:03d}-{role}"].astype("float64")
            held_raw[role]=x
            native=review.adapter(width)
            pca=bases[role+"_basis"]
            mu=bases[role+"_mean"]
            assert np.max(abs(pca.T@pca-np.eye(4)))<TOL and pca.shape==(width,4)
            assert review.sha(pca.astype("<f8").tobytes())==g["fitting"]["role_fits"][role]["basis_sha256"]
            assert review.sha(mu.astype("<f8").tobytes())==g["fitting"]["role_fits"][role]["mean_sha256"]
            for key,A,m in (("native",native,np.zeros(width)),("pca",pca*np.sqrt(8/width),mu)):
                theta=(x-m)@A
                a,b=theta[review.I],theta[review.J]
                delta=a-b
                assert np.max(abs(delta-np.array(item[key]["roles"][role]["wire_differences"])))<TOL
                values=review.scores(x-m,A,False)
                Y=np.array(item[key]["roles"][role]["scores"])
                maxima["score"]=max(maxima["score"],np.max(abs(values-Y)))
                ener=float(np.sum(delta**2)*width/8/np.sum((x[review.I]-x[review.J])**2))
                maxima["energy"]=max(maxima["energy"],abs(ener-item[key]["roles"][role]["energy_retained"]))
                scores[key,role]=values
                functions[key,role]=(lambda z,A=A,m=m: review.scores(z-m,A,False))
                angles[key,role]=(ener,float(np.max(abs(delta))))
            cosine=np.sum(x[review.I]*x[review.J],axis=1)/(np.linalg.norm(x[review.I],axis=1)*np.linalg.norm(x[review.J],axis=1))
            maxima["cosine"]=max(maxima["cosine"],np.max(abs(cosine-item["full_cosine"][role])))
            counter[role]+=int(angles["pca",role][0]>=2*angles["native",role][0])
            value=scores["pca",role]
            tails[role]+=int(np.count_nonzero((value<.01)|(value>.99)))
        for k in ("native","pca"):
            s=held_raw["student"]
            f=functions[k,"student"]
            target=scores[k,"teacher"]
            losses={"huber":lambda z:.5*np.mean((f(z)-target)**2,axis=-1),
                    "signed_score":lambda z:f(z)@np.linspace(-.7,.9,4)}
            for name,fun in losses.items():
                grad=review.differentiate(s,fun)
                norm=np.linalg.norm(grad)
                direction=((np.arange(grad.size)*37+19)%101-50).reshape(grad.shape)
                signed=np.sum(direction*grad)/np.linalg.norm(direction)
                expected=item[k]["raw_gradients"][name]
                maxima["gradient_l2"]=max(maxima["gradient_l2"],abs(norm-expected["l2"]))
                maxima["signed_gradient_projection"]=max(maxima["signed_gradient_projection"],abs(signed-expected["signed_fixed_direction"]))
                if k=="pca" and name=="huber":
                    rms=float(np.sqrt(np.mean((f(s)-target)**2)))
                    counter["response"]+=int(norm>=1e-6 and rms>=.02)
            assert item[k]["parity_pass"] and max(item[k]["closed_vs_dense_max_abs"].values())<=TOL
        results[n]={r:dict(native_energy=angles["native",r][0],pca_energy=angles["pca",r][0],
                           ratio=angles["pca",r][0]/angles["native",r][0],pca_max_abs_angle=angles["pca",r][1])
                    for r in held_raw}
    assert max(maxima.values())<TOL
    gate=all(counter[k]>=2 for k in counter) and all(v<=6 for v in tails.values())
    assert gate==g["advance"] and counter["response"]==g["gate_components"]["response"]
    assert all(counter[k]==g["gate_components"]["energy"][k] and [tails[k],12]==g["gate_components"]["near_saturated"][k] for k in tails)
    return dict(independent_pass=gate,rows=results,max_receipt_errors=maxima,pass_counts=counter,tail_counts=tails,
                compact_sha256=REF,returned_basis_sha256=review.sha(basis_bytes),returned_geometry_sha256=review.sha(metrics_bytes))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--repo",type=Path,required=True)
    a.add_argument("--return-commit",required=True)
    a.add_argument("--return-dir",required=True)
    args=a.parse_args()
    review.psutil.Process().cpu_affinity([1])
    def get(ref,path): return subprocess.check_output(["git","-C",str(args.repo),"show",ref+":"+path])
    out=args.return_dir.rstrip("/")+"/"
    print(json.dumps(replay(get(args.return_commit,out+"frozen-bases.npz"),get(args.return_commit,out+"geometry.json"),
                            get(C,P+"selected-native-rows.npz")),sort_keys=True,indent=2,allow_nan=False))
