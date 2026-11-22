"""Recover explicit Hilbert–Schmidt projection residuals on the sealed first-seed panels."""
import argparse
import pathlib
import sys
import torch
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import run_surrogate_trials as rt
from qrkd import surrogates as sur


def density(psi):
    return (psi[:,:,None]*psi.conj()[:,None,:]).flatten(1)


def check(raw,pairs,mapping):
    coord=sur.coordinates(raw.double(),sur.STRONG)
    psi=sur.compiled_yz3(coord)
    rho=density(psi)
    landmarks=density(mapping.landmark_states)
    basis=landmarks.T @ mapping.transform.to(landmarks.dtype)
    embedding=(rho @ basis.conj()).real
    residual=rho-embedding.to(basis.dtype)@basis.T
    proj=basis.conj().T@basis
    l,r=pairs.unbind(1)
    actual=mapping.from_rows(coord,pairs)
    reference=(psi[l].conj()*psi[r]).sum(1).abs().square()
    identity=(residual[l].conj()*residual[r]).sum(1).real
    q=residual.abs().square().sum(1)
    gap=(reference-actual-identity).abs().max().item()
    bound_violation=((reference-actual).abs()-(q[l]*q[r]).sqrt()).max().item()
    return {"max_projection_identity_residual":gap,"max_bound_excess":bound_violation,
            "orthogonality_max_error":(proj-torch.eye(proj.shape[0],dtype=proj.dtype)).abs().max().item(),
            "discarded_density_weight_median":q.median().item(),"discarded_density_weight_p95":q.quantile(.95).item(),
            "discarded_density_weight_max":q.max().item(),"kernel_rmse":(reference-actual).square().mean().sqrt().item(),
            "identity_pass_3e_7":gap<=3e-7 and bound_violation<=3e-7}


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=pathlib.Path)
    p.add_argument("raw",type=pathlib.Path)
    p.add_argument("output",type=pathlib.Path)
    a=p.parse_args()
    rt.PROCESS.cpu_affinity([rt.CFG["compute_cpu"]]);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    prior=a.canonical/"artifacts/SUR-001-D1-20261122"
    cohort=rt.read(rt.HERE/"cohorts.json")
    pairs=torch.tensor(cohort["probe_pairs"])
    seed=rt.CFG["seeds"][0]
    checks={}
    for cond in rt.CFG["arms"]:
        for arm in ("STRUCT","ONLINE16"):
            for step in rt.CFG["probe_steps"]:
                for role in ("student","teacher"):
                    path=prior/"fit"/f"mnist-EXT-YZ3-F-v1-{role}"/"NY-refresh.pt"
                    fixed=rt.st.frozen_map("NY16",path)
                    current=fixed
                    past=[s for s in rt.CFG["refresh_after"] if s<=step]
                    if past:
                        saved=torch.load(a.raw/"states"/f"{cond}.{seed}.{arm}.refresh{past[-1]}.pt",weights_only=True)[role]
                        current=sur.Surrogate("NY",sur.STRONG,**saved)
                    for view in ("clean","shifted"):
                        key=f"{cond}.{arm}.step{step}" if role=="student" else "teacher"
                        with np.load(a.raw/"panels"/f"{key}.{view}.npz",allow_pickle=False) as f:
                            x=torch.from_numpy(f["tap"])
                        for method,m in (("NY16",fixed),("ONLINE16",current)):
                            checks[f"{cond}/{arm}/{role}/{view}/{step}/{method}"]=check(x,pairs,m)
    rt.save(a.output,{"seed":seed,"checks":checks,"failures":sum(not v["identity_pass_3e_7"] for v in checks.values())})


if __name__=="__main__":
    main()
