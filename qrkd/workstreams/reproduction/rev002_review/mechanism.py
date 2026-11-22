"""Relation finite differences, cutoff guard, paired diagnostics and timing scope."""
from audit import *
import importlib.util
spec=importlib.util.spec_from_file_location("independent_apx",ROOT/"workstreams/reproduction/apx002_review/oracle.py")
oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
def yz(raw):
    def row(x):
        tiles=[t for a in np.array_split(x,2,axis=1) for t in np.array_split(a,2,axis=2)]
        feat=np.r_[[v.mean() for v in tiles],[np.sqrt((v*v).mean()+1e-8) for v in tiles]]
        angles=np.tanh(feat/np.sqrt(1+np.mean(feat*feat)))*np.pi/2
        state=np.zeros(16,dtype=complex);state[0]=1
        for _ in range(3):
            for q in range(4):
                low=np.array([i for i in range(16) if not i&(1<<q)]);high=low+(1<<q)
                a,b=angles[q]/2,angles[4+q]/2;c,s=np.cos(a),np.sin(a)
                v=state[low].copy();w=state[high].copy()
                state[low]=np.exp(-1j*b)*(c*v-s*w);state[high]=np.exp(1j*b)*(s*v+c*w)
            for q in range(3):
                lo=np.array([i for i in range(16) if i&(1<<q) and not i&(2<<q)]);hi=lo+(2<<q)
                state[lo],state[hi]=state[hi].copy(),state[lo].copy()
        return state
    a,b=map(row,raw)
    return np.abs(np.vdot(a,b))**2
def numerical(n):
    source=CAN/"data/vision/MNIST/raw/train-images-idx3-ubyte"
    px=np.memmap(source,"uint8","r",offset=16,shape=(60000,28,28))
    probes=n.EN["physical_ids"]["probe"];p=torch.tensor([[0,1]])
    student=n.build_vision_model("mnist","student").eval();student.load_state_dict(loadpt(OUT/"YZ3-ONLINE16-64.pt"))
    teacher=n.build_vision_model("mnist","teacher").eval();teacher.load_state_dict(loadpt(CAN/"artifacts/base002-comparative-teacher-mnist-d1/teacher.pt")["model"])
    errs=[]
    for role,model in [("teacher",teacher),("student",student)]:
        for view in (False,True):
            with torch.no_grad():features=model.forward_features(images(px,probes,view))[1]
            for arm in ["R2-exact","R2-cap1","R2-cap2","YZ3-exact"]:
                x=features[[3,7]].detach().double().requires_grad_()
                def scalar(a):
                    if arm.startswith("R2"):return oracle.values(a.flatten(1),p,"f2",arm=="R2-cap1")[0].item()
                    return yz(a.numpy())
                exact=n.surrogates.Surrogate("STRUCT",n.surrogates.STRONG)
                v=values(n,arm,role,x,p,{"teacher":exact,"student":exact})[0];grad,=torch.autograd.grad(v,x)
                d=torch.sin(torch.arange(x.numel(),dtype=x.dtype)*.07+.2).reshape_as(x);d/=d.norm()
                z=x.detach();deriv=float((grad*d).sum());e=2.5e-6
                ref=scalar(z);fd=(scalar(z+e*d)-scalar(z-e*d))/(2*e)
                errs.append({"arm":arm,"role":role,"view":view,"value":abs(v.item()-ref),"derivative":abs(deriv-fd),"fd":fd})
    assert max(r["value"] for r in errs)<1e-10 and max(r["derivative"] for r in errs)<5e-6
    tie=torch.tensor([[np.pi/2,0,0,0],[.3,.2,.1,0]],dtype=torch.float64)
    try:n.apx.side_values(tie,p,"f2","cap1")
    except n.apx.CutoffBoundary as exc:gap=exc.gap;assert exc.cut==0 and exc.row==0 and gap<=1e-10
    else:raise AssertionError("nonunique Schmidt vector accepted")
    for sign in [-1,1]:
        a=tie.clone();a[0,0]+=sign*1e-5
        assert abs(n.apx.side_values(a,p,"f2","cap1").item()-oracle.values(a,p,"f2",True).item())<1e-9
    return {"controlled_tie_relative_gap":gap,"real_value_fd":errs}
def account(n):
    actual=read(PRODUCER/"cost_and_weight_fd.json");ref=actual["resource"]
    old=CAN/"artifacts/SUR-001-D1-20261122";f=read(old/"frontier.json")["mnist/EXT-YZ3-F-v1"]["NY-refresh/both/fresh"]
    bank=read(CAN/"artifacts/BANK-001-B1-MNIST-20261122/manifest.json");source=read(CAN/"artifacts"/bank["source_trajectory_run"]/"manifest.json");man=read(old/"manifest.json")
    loadtime=read(PRODUCER/"setup.json")["map_provision_wall"]
    cold={"fit_only":f["cold_candidate_fit_s"]+loadtime,"target_search_and_bank":f["cold_search_s"]+bank["elapsed_wall_s"]+loadtime,"whole_survey_source":sum(man["evaluation_cell_wall_seconds"].values())+man["fit_wall_seconds"]+source["wall_seconds"]+bank["elapsed_wall_s"]+loadtime}
    assert max(abs(v-ref["separately_charged_nystrom_provision"][k]) for k,v in cold.items())<1e-10
    out={};times={}
    for seed in n.CFG["seeds"]:
        for arm in n.CFG["arms"]:
            r=read(PRODUCER/f"{seed}-{arm}/result.json")
            net=r["full_cell_wall"]-(r["diagnostic_wall"]+r["checkpoint_serialization_wall"])
            assert abs(net-next(t for t in ref["raw_deployment"][arm] if t["seed"]==seed)["deployment_wall"])<1e-9
            times[seed,arm]=net
    for arm in n.CFG["arms"]:
        comparator="YZ3-exact" if arm.startswith("YZ3") else "R2-exact"
        delta=np.array([times[s,comparator]-times[s,arm] for s in n.CFG["seeds"]])
        m=delta.mean();ci=(m+np.array([-1,1])*delta.std(ddof=1)/math.sqrt(6)*student_t.isf(.025,5)).tolist()
        registered=ref["marginal_and_total"][arm]
        assert max(abs(np.array(ci)-registered["marginal_savings"]["ci95"]))<1e-9
        be={}
        for tag,amount in cold.items():
            charge=amount if arm in ("YZ3-NY16","YZ3-ONLINE16") else 0
            be[tag]=max(1,math.ceil(charge/m)) if m>0 else None
            assert be[tag]==registered[tag]["integer_point_break_even"]
        out[arm]={"mean_savings_s":m,"unadjusted_95":ci,"point_break_even":be}
    fd=actual["weight_finite_differences"];assert len(fd)==7 and max(abs(v-r["ad"]) for r in fd for v in r["fd"])<3e-6
    counts=ref["pair_counts_per_complete_student"]
    for arm in ("YZ3-NY16","YZ3-ONLINE16"):
        assert counts[arm]["live_Nystrom_cross_kernels"]==2*16*16*64 and counts[arm]["relation_pairs"]==32*64
    assert counts["YZ3-ONLINE16"]["additional_refit_gram_values"]==3*2*16*16
    return dict(cold_s=cold,paired=out,deployment_measured="whole cell minus checkpoint serialization and first-step gradient archive")
def diag(n):
    d=read(PRODUCER/"diagnostics.json");counts={};rs={};bound=0
    for row in d["cells"]:
        arm=row["arm"];res=row["result"]
        if res.get("status")=="unavailable_cutoff":bound+=1;continue
        for view in ("clean","shifted"):
            a=res[view];joint=True
            for role in ("student","teacher"):
                q=a[role];j=q["signed_endpoint_vjp"];ok=q["rmse"]<=.02 and j["relative"] is not None and j["relative"]<=.10 and j["cosine"] is not None and j["cosine"]>=.95
                assert ok==q["passes"];joint &=ok
            assert joint==a["joint_numerical_pass"]
            key=f"{arm}/{view}";counts.setdefault(key,[0,0]);counts[key][0]+=int(joint);counts[key][1]+=1
            if view=="shifted" and row["step"]==64:
                rs.setdefault(arm,[]).append([a["student"]["rmse"],a["student"]["signed_endpoint_vjp"]["relative"],a["teacher"]["rmse"],a["teacher"]["signed_endpoint_vjp"]["relative"]])
    assert len(d["cells"])==180
    return dict(cells=180,unavailable=bound,joint_passes=counts,shifted_step64_role_ranges={a:np.array(v).T[[0,1,2,3]].tolist() for a,v in rs.items()})
if __name__=="__main__":
    torch.set_num_interop_threads(1)
    n=snapshot(OUT);out={"numerical":numerical(n),"diagnostics":diag(n),"cost":account(n)}
    save(OUT/"mechanism-audit.json",out);print(out["cost"])
