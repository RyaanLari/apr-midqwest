"""Recompute before/after Nyström transport on frozen weights without reading source labels."""
from audit import *
def check():
    n=snapshot(OUT);raw=PRODUCER
    mf=read(raw/"manifest.json")
    assert sha(raw/"manifest.json")=="d1787ea0831df99e2b063c14496737c287dd9e744653f47a7f6b3059f4fbaf43"
    assert len(mf["files"])==319
    for rel,m in mf["files"].items():assert (raw/rel).stat().st_size==m["bytes"] and sha(raw/rel)==m["sha256"]
    fit=CAN/"artifacts/SUR-001-D1-20261122/fit"
    old={r:loadpt(fit/f"mnist-EXT-YZ3-F-v1-{r}/NY-refresh.pt") for r in ("student","teacher")}
    px=np.memmap(CAN/"data/vision/MNIST/raw/train-images-idx3-ubyte",dtype="uint8",mode="r",offset=16,shape=(60000,28,28))
    ids=n.EN["physical_ids"]["probe"];pp=np.array([divmod(x,32) for x in n.EN["probe_pair_flat_indices"]])
    teacher=n.build_vision_model("mnist","teacher").eval();teacher.load_state_dict(loadpt(CAN/"artifacts/base002-comparative-teacher-mnist-d1/teacher.pt")["model"])
    record=read(raw/"diagnostics.json")["same_checkpoint_pre_post_refit"];err=0.;counts={};enc={}
    for row in record:
        seed=row["seed"];step=row["step"];folder=raw/f"{seed}-YZ3-ONLINE16"
        student=n.build_vision_model("mnist","student").eval();student.load_state_dict(loadpt(folder/f"step{step}.pt"))
        assert n.model_digest(student)==row["fixed_weights"]
        before=old if step==16 else loadpt(folder/f"map{step-16}.pt")
        after=loadpt(folder/f"map{step}.pt")
        for view in ("clean","shifted"):
            for moment,mapset in (("immediately_before_refit",before),("immediately_after_refit",after)):
                joint=True
                for role,model in (("student",student),("teacher",teacher)):
                    key=(row["fixed_weights"] if role=="student" else role,view)
                    if key not in enc:
                        with torch.no_grad():
                            feat=model.forward_features(images(px,ids,view=="shifted"))[1].double()
                            angle=n.surrogates.coordinates(feat,n.surrogates.STRONG)
                            enc[key]=n.surrogates.compiled_yz3(angle).numpy()
                    z=enc[key];gram=np.abs(z.conj()@z.T)**2
                    d=mapset[role];lm=d["landmark_states"].numpy();transform=d["transform"].numpy()
                    embed=(np.abs(z.conj()@lm.T)**2)@transform
                    x=(embed@embed.T-gram)[pp[:,0],pp[:,1]]
                    gold=row[moment][view][role]
                    err=max(err,abs(float(np.sqrt(np.mean(x*x)))-gold["rmse"]))
                    j=gold["signed_endpoint_vjp"]
                    joint &= float(np.sqrt(np.mean(x*x)))<=.02 and j["relative"] is not None and j["relative"]<=.10 and j["cosine"] is not None and j["cosine"]>=.95
                assert bool(joint)==row[moment][view]["joint_numerical_pass"]
                counts[f"{moment}/{view}"]=counts.get(f"{moment}/{view}",0)+int(joint)
    assert err<1e-8 and len(record)==18
    ans={"manifest_members":319,"same_checkpoint_refits":18,"role_view_time_rmse_rechecks":144,"max_rmse_abs_error":err,"counts_of_18":counts}
    save(OUT/"refit-audit.json",ans);print(ans)
if __name__=="__main__":
    torch.set_num_interop_threads(1);check()
