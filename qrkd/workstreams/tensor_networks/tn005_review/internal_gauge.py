"""Check canonical isometries and an explicit internal GL(2) gauge reparametrization."""
from verify import ROOT, tm, torch, np, subprocess, Path, sys, time, json, datetime, timezone

def physical(sites):
    state = sites[0].reshape(2, -1)
    for site in sites[1:]:
        state = torch.einsum("al,lbr->abr", state, site).reshape(-1, site.shape[-1])
    return state[:, 0]

def main():
    start = time.perf_counter()
    rng = np.random.default_rng(1753)
    x = torch.from_numpy(rng.uniform(-0.8, 0.8, size=5)).requires_grad_()
    spec = tm.KernelSpec(5,3)
    sites = tm._one_row(x, spec, tm.TruncationSpec(2), 2, True, [])
    left_errors=[]
    for site in sites[:-1]:
        q = site.reshape(-1,site.shape[-1])
        left_errors.append(float((q.T @ q - torch.eye(q.shape[1],dtype=q.dtype)).abs().max().detach()))
    before = physical(sites)
    gauged = list(sites)
    gauge = x.new_tensor([[1.1,-0.375],[0.525,0.81]])
    inverse = torch.linalg.inv(gauge)
    gauged[1] = gauged[1] @ gauge
    gauged[2] = torch.einsum("ij,jst->ist",inverse,gauged[2])
    after = physical(gauged)
    weight = torch.from_numpy(rng.normal(size=32))
    gb, = torch.autograd.grad(before, x, weight, retain_graph=True)
    ga, = torch.autograd.grad(after, x, weight)
    err = {"left_isometry_max":max(left_errors), "state_norm":abs(float(torch.linalg.vector_norm(before).detach())-1),
           "internal_gauge_state":float((before-after).abs().max().detach()),
           "internal_gauge_vjp":float((gb-ga).abs().max()),"nonzero_vjp_norm":float(torch.linalg.vector_norm(gb))}
    assert max(v for k,v in err.items() if k!="nonzero_vjp_norm") < 2.e-10 and err["nonzero_vjp_norm"]>1.e-3
    p = torch.tensor([[0,1]])
    zspec = tm.KernelSpec(6,4)
    charts = {}
    for name, row in [("left_gauge", [0.]*6), ("right_gauge", [0.,.3,.3,.3,0.,0.])]:
        bank = torch.tensor([row,row],dtype=torch.float64)
        rejected = None
        try:
            tm.input_vjp(bank,p,bank.new_ones(1),zspec,tm.TruncationSpec(2))
        except tm.UnsupportedTruncationGradient as ex:
            rejected = ex.event
        forward = tm.pair_values(bank,p,zspec,tm.TruncationSpec(2,"forward_only"))
        exact = tm.input_vjp(bank,p,bank.new_ones(1),zspec,tm.TruncationSpec(8))
        assert rejected is not None and rejected["kind"]==name and rejected["relative_condition"]==0
        assert not forward.values.requires_grad and abs(forward.values.item()-1)<2.e-10 and float(exact.abs().max())<2.e-10
        charts[name]={"row":row,"event":rejected,"diagnostic_value":forward.values.item(),
                      "exact_gradient_max":float(exact.abs().max())}
    return {"gauge":gauge.tolist(),"left_site_isometry_errors":left_errors,"errors":err,
            "actual_public_chart_rejections":charts,"status":"passed","time_s":time.perf_counter()-start}

if __name__=="__main__":
    path=Path(sys.argv[1])
    path.mkdir(parents=True,exist_ok=False)
    record={"run":"TN-005-R1G2-20261122","code":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "clean":not subprocess.check_output(["git","status","--porcelain"],text=True).strip(),
            "start_utc":datetime.now(timezone.utc).isoformat(),"status":"running"}
    try:
        record.update(main())
    except Exception as ex:
        record.update(status="failed",error=repr(ex))
        raise
    finally:
        record["end_utc"]=datetime.now(timezone.utc).isoformat()
        (path/"gauge.json").write_bytes((json.dumps(record,indent=2)+"\n").encode())
        print(record)
