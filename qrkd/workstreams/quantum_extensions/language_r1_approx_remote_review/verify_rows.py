"""Verify the 48 source rows and differentiate the two independent objectives from raw bytes."""
from io import BytesIO
import json
import math
from zipfile import ZipFile

import audit
from audit import account, np, review
import torch

RETURN="a69940bce95e3c8dee7cd549c56710431d875689"
PREFIX=audit.P+"selected-native-rows/"
ARCHIVE="2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460"
PAIRS=tuple(review.EDGES)


def unpack():
    manifest=json.loads(account.blob(RETURN,PREFIX+"manifest.json"))
    data=account.blob(RETURN,PREFIX+"selected-native-rows.npz")
    assert len(data)==manifest["archive_bytes"]==113518 and account.sha(data)==manifest["archive_sha256"]==ARCHIVE
    registry=audit.item("LOCAL-ARRAYS.json")
    enrollment=audit.item("enrollment.json")
    assert manifest["source_registry_sha256"]==account.sha(account.blob(audit.C,audit.P+"LOCAL-ARRAYS.json"))
    assert manifest["enrollment_sha256"]==account.sha(account.blob(audit.C,audit.P+"enrollment.json"))
    batches={b["actual_zero_based"]:b for b in enrollment["batches"]}
    result={}
    total=0
    with ZipFile(BytesIO(data)) as handle:
        assert handle.namelist()==[m["member"] for m in manifest["members"]] and len(handle.namelist())==12
        for m in manifest["members"]:
            n,role=m["batch_index"],m["role"]
            batch=batches[n]
            file_bytes=handle.read(m["member"])
            assert len(file_bytes)==m["member_bytes"] and account.sha(file_bytes)==m["member_sha256"]
            a=np.load(BytesIO(file_bytes),allow_pickle=False)
            width={"student":384,"teacher":768}[role]
            name=f"fit-{n:03d}-hidden-and-vjps.npz"
            assert m["source_npz"]==name and m["source_npz_key"]==role+"_hidden"
            assert m["source_npz_bytes"]==registry["array_files"][name]["bytes"] and m["source_npz_sha256"]==registry["array_files"][name]["sha256"]
            assert m["source_shape"]==[4,128,width] and m["source_dtype"]==m["selected_dtype"]==a.dtype.str=="<f4"
            assert list(a.shape)==m["selected_shape"]==[4,width] and a.flags.c_contiguous and np.isfinite(a).all()
            assert a.nbytes==m["selected_raw_bytes"] and account.sha(a.tobytes())==m["selected_raw_sha256"]
            total+=a.nbytes
            assert len(m["row_map"])==4
            for i,r in enumerate(m["row_map"]):
                assert r["selected_row_index"]==i and r["source_physical_window_index"]==0
                assert r["source_token_position"]==batch["positions_row0"][i] and r["source_key"]==batch["keys"][i]
                assert a[i].nbytes==r["row_raw_bytes"] and account.sha(a[i].tobytes())==r["row_raw_sha256"]
            result[n,role]=a
    assert total==manifest["numeric_payload_bytes"]==110592
    return batches,result


def torch_forward(raw,pos,gaussian):
    # Physical row zero only. Other raw hidden coordinates remain live sentinel inputs.
    x=raw[0,pos].reshape(4,32,-1).mean(-1)*(1/math.sqrt(32))
    ix=torch.tensor(PAIRS,dtype=torch.long)
    d=(x[ix[:,0]]-x[ix[:,1]]).reshape(4,8,4).sum(1)
    if gaussian:
        return torch.exp(-.25*d.square().sum(-1))
    return torch.cos(d/2).square().prod(-1)


def evaluate(n,batch,source,direction):
    case=audit.item(f"fit-{n:03d}.json")
    pos=batch["positions_row0"]
    fields=("r1","gaussian")
    s,t=(source[n,k] for k in ("student","teacher"))
    # Independently pool actual raw coordinates by contiguous native bins and wire pattern.
    d64={}
    native_scores={}
    gap_angles=gap_scores=0.
    for role,raw in (("student",s),("teacher",t)):
        a=raw.astype("float64")
        A=review.adapter(raw.shape[1])
        theta=a@A
        d=theta[review.I]-theta[review.J]
        gap_angles=max(gap_angles,float(np.max(abs(d-np.array(case["per_role_signed_angles_radians"][role])))))
        assert gap_angles<2e-14
        d64[role]=d
        for m,key in enumerate(fields):
            v=review.scores(a,A,bool(m))
            err=np.max(abs(v-case["precision"]["independent_fp64"][role+"_scores"][key]))
            gap_scores=max(gap_scores,err)
            assert err<2e-14
    raw32={k:torch.full((4,128,width),3.125,dtype=torch.float32) for k,width in (("student",384),("teacher",768))}
    for role,x in (("student",s),("teacher",t)):
        raw32[role][0,pos]=torch.from_numpy(x.copy())
        raw32[role].requires_grad_()
    active=np.zeros((4,128),dtype=bool)
    active[0,pos]=True
    results={}
    fp32errors={}
    for m,key in enumerate(fields):
        def score(x): return review.scores(x,review.adapter(384),bool(m))
        fixed=review.scores(t.astype("float64"),review.adapter(768),bool(m))
        def loss(x): return .025*np.mean((score(x)-fixed)**2,axis=-1)/2
        def signed(x): return score(x)@np.linspace(-.7,.9,4)
        v=torch_forward(raw32["student"],pos,bool(m))
        w=torch_forward(raw32["teacher"].detach(),pos,bool(m))
        ls=.025*torch.nn.functional.huber_loss(v,w,delta=1.,reduction="mean")
        local={}
        for role,obs in (("student",v),("teacher",w)):
            published=case["precision"]["native_fp32"][role+"_scores"][key]
            diff=float(np.max(abs(obs.detach().numpy()-published)))
            assert diff<3e-6
            local[role+"_score_vs_peer_fp32"]=diff
        ld=abs(ls.item()-case["precision"]["native_fp32"][key+"_weighted_huber"])
        assert ld<3e-6
        local["weighted_huber_vs_peer_fp32"]=ld
        for kind,op,f in (("weighted_huber",ls,loss),("signed_score",v@torch.tensor(np.linspace(-.7,.9,4),dtype=v.dtype),signed)):
            g,tg=torch.autograd.grad(op,(raw32["student"],raw32["teacher"]),allow_unused=True,retain_graph=True)
            arr=g.numpy()
            assert tg is None and not np.any(arr[~active])
            rawg=review.differentiate(s.astype("float64"),f)
            assert np.count_nonzero(rawg)==1536
            discrepancy=np.max(abs(rawg-arr[0,pos].astype(np.float64)))
            assert discrepancy<3e-7
            oracle=audit.vjp_full(d64["student"],key,.025/4*(score(s.astype("float64"))-fixed) if kind=="weighted_huber" else np.linspace(-.7,.9,4),pos)
            assert np.max(abs(oracle[0,pos]-rawg))<2e-15
            local[kind+"_fp32_vs_independent_fp64_raw_coordinate_max"]=float(discrepancy)
            results[kind,key]=arr.astype(np.float64)
        fp32errors[key]=local
    methods={}
    for kind in ("weighted_huber","signed_score"):
        stats=audit.stats(results[kind,"r1"],results[kind,"gaussian"],direction)
        peer=case["precision"]["native_fp32"][kind+"_full_student_input_vjp"]
        # Keep the original strict comparison as a diagnostic. The peer and local machines have
        # separate FP32 kernels. Propagate both measured raw-coordinate errors for angular units.
        angle_bound=0.
        for method,field in (("r1","reference_l2"),("gaussian","candidate_l2")):
            localerr=fp32errors[method][kind+"_fp32_vs_independent_fp64_raw_coordinate_max"]
            peererr=case["fp32_vs_fp64_oracle"][method][kind+"_max_abs"]
            l2_error=math.sqrt(1536)*(localerr+peererr+2e-15)
            chord=l2_error/math.sqrt(stats[field]*peer[field])
            angle_bound+=math.degrees(2*math.asin(min(1.,chord/2)))
        strict_misses={}
        for k in stats:
            atol=2e-6 if k in ("angle_degrees","relative_difference_l2","cosine","candidate_reference_norm_ratio") else 2e-9
            if not np.isclose(stats[k],peer[k],atol=atol,rtol=2e-5):
                strict_misses[k]=float(abs(stats[k]-peer[k]))
                assert k=="angle_degrees" and strict_misses[k]<=angle_bound
        methods[kind]={k:float(stats[k]) for k in ("relative_difference_l2","cosine","directional_difference")}
        methods[kind].update(peer_angle_difference_degrees=abs(stats["angle_degrees"]-peer["angle_degrees"]),
                             cross_host_angle_bound_degrees=angle_bound,original_strict_misses=strict_misses)
    return dict(max_raw_to_wire_vs_peer_fp64=gap_angles,max_raw_score_vs_peer_fp64=gap_scores,
                native_fp32_vs_peers_and_oracle=fp32errors,full_fp32_VJP=methods,inactive_grad_coordinates=195072,
                active_coordinates_perturbed_per_student_VJP=1536)


if __name__=="__main__":
    review.psutil.Process().cpu_affinity([1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    batches,source=unpack()
    direction=((37*np.arange(4*128*384)+19)%101-50).astype(np.float64)
    direction/=np.linalg.norm(direction)
    cases={n:evaluate(n,batch,source,direction) for n,batch in sorted(batches.items())}
    print(json.dumps(dict(archive_commit=RETURN,original_return=audit.C,numeric_raw_bytes=110592,active_hidden_rows=48,
                          archive_sha256=ARCHIVE,torch=str(torch.__version__),cases=cases,model_calls=0,
                          torch_cuda_initialized=torch.cuda.is_initialized(),inputs_sha256=account.SOURCES),indent=2,sort_keys=True))
