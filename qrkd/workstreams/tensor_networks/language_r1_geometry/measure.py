"""Read authenticated training-row Git blobs, measure native geometric retention with one CPU."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
from zipfile import ZipFile

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[3]
RAW="a69940bce95e3c8dee7cd549c56710431d875689"
REVIEW="0c77e162c1f270d912a1514ef6dffb3108231fd7"
REG="746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d"
FOLDER="handoff/language-minilm-v1/peer/fit-only-alternative/"
SELECT=FOLDER+"selected-native-rows/"
PARSER="workstreams/quantum_extensions/language_r1_approx_remote_review/"
PANELS={"native":[(0,1),(1,2),(0,1),(2,3)],"all_six":list(combinations(range(4),2))}
HASH={}
def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)
def blob(ref):
    data=git("show",ref)
    HASH[ref]=sha256(data).hexdigest()
    return data
def read(ref):
    return json.loads(blob(ref))
def close(x,y,rtol=3e-13,atol=2e-13):
    np.testing.assert_allclose(x,y,atol=atol,rtol=rtol)

def authenticate():
    m=read(RAW+":"+SELECT+"manifest.json")
    archive=blob(RAW+":"+SELECT+m["archive_file"])
    assert len(archive)==m["archive_bytes"]==113518
    assert sha256(archive).hexdigest()==m["archive_sha256"]=="2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460"
    e=read(m["enrollment_git_ref"]);r=read(m["source_registry_git_ref"])
    assert HASH[m["enrollment_git_ref"]]==m["enrollment_sha256"] and HASH[m["source_registry_git_ref"]]==m["source_registry_sha256"]
    checked=read(REVIEW+":"+PARSER+"selected_rows.json")
    assert checked["archive_sha256"]==m["archive_sha256"] and checked["active_hidden_rows"]==48
    parser=blob(REVIEW+":"+PARSER+"verify_rows.py")
    assert b'reshape(4,32,-1).mean(-1)' in parser
    batches={v["actual_zero_based"]:v for v in e["batches"]}
    arr={}; byte_count=0
    with ZipFile(BytesIO(archive)) as z:
        assert z.namelist()==[k["member"] for k in m["members"]]
        for k in m["members"]:
            n,role=k["batch_index"],k["role"]
            b=batches[n];width={"student":384,"teacher":768}[role]
            assert k["source_shape"]==[4,128,width] and k["source_npz_key"]==role+"_hidden"
            original=r["array_files"][k["source_npz"]]
            assert (k["source_npz_bytes"],k["source_npz_sha256"])==(original["bytes"],original["sha256"])
            member=z.read(k["member"])
            assert sha256(member).hexdigest()==k["member_sha256"] and len(member)==k["member_bytes"]
            a=np.load(BytesIO(member),allow_pickle=False)
            assert a.shape==(4,width) and a.dtype.str=="<f4" and np.isfinite(a).all() and a.flags.c_contiguous
            assert sha256(a.tobytes()).hexdigest()==k["selected_raw_sha256"] and a.nbytes==k["selected_raw_bytes"]
            for j,item in enumerate(k["row_map"]):
                assert item["selected_row_index"]==j and item["source_physical_window_index"]==0
                assert item["source_token_position"]==b["positions_row0"][j] and item["source_key"]==b["keys"][j]
                assert sha256(a[j].tobytes()).hexdigest()==item["row_raw_sha256"]
            assert list(map(tuple,b["relative_pair_order"]))==PANELS["native"]
            arr[n,role]=a.astype(np.float64);byte_count+=a.nbytes
    assert len(arr)==12 and byte_count==m["numeric_payload_bytes"]==110592
    return batches,arr

def components(x,y):
    b=x.size//32
    d=x-y
    means=d.reshape(32,b).mean(axis=1)
    bins=np.repeat(means,b)
    wire_means=means.reshape(8,4).mean(axis=0)
    projected=np.repeat(np.tile(wire_means,8),b)
    # Independent orthonormal columns with disjoint raw-coordinate support.
    q=(np.arange(x.size)//b)%4
    H=np.eye(4)[q]/math.sqrt(x.size/4)
    P=H@(H.T@d)
    close(H.T@H,np.eye(4));close(P,projected)
    delta=means.reshape(8,4).sum(axis=0)/math.sqrt(32)
    close(delta,math.sqrt(8/x.size)*(H.T@d))
    raw=float(d@d);bin_energy=float(bins@bins);wire=float(P@P);angle=float(delta@delta)
    common=x.size*float(d.mean())**2
    close(raw,float((d-bins)@(d-bins))+float((bins-P)@(bins-P))+wire)
    close(wire,x.size/8*angle)
    # Stable distance from product via the telescoping sum of conditional losses:
    # 1-product(1-sin²) = sum_q sin²_q product_{j<q}cos²_j.
    sin2=np.sin(delta/2)**2
    one_minus=float(np.sum(sin2*np.cumprod(np.r_[1.,(1-sin2)[:-1]])))
    k=float(np.prod(np.cos(delta/2)**2))
    close(one_minus,1-k,atol=2e-15)
    mag=float(np.linalg.norm(x)*np.linalg.norm(y))
    cd=1-float(x@y)/mag if mag>0 else None
    assert wire<=bin_energy+2e-10 and bin_energy<=raw+2e-10 and 4*one_minus<=angle+2e-12
    return {"raw_sq":raw,"bin_sq":bin_energy,"wire_sq":wire,"common_sq":common,
            "bin_share":bin_energy/raw if raw else None,"wire_share":wire/raw if raw else None,
            "wire_of_bin":wire/bin_energy if bin_energy else None,"mean_of_wire":common/wire if wire else None,
            "angle_sq":angle,"angle_norm":math.sqrt(angle),"max_abs_wire_gap":float(np.max(abs(delta))),
            "gate_fraction":4*one_minus/angle if angle else None,"r1":k,"r1_distance":one_minus,"raw_cosine_distance":cd}

def ranks(vals):
    if any(v is None for v in vals):
        return None
    order=sorted(range(len(vals)),key=vals.__getitem__)
    out=np.zeros(len(vals))
    first=0
    while first<len(order):
        last=first+1
        while last<len(order):
            a,b=vals[order[first]],vals[order[last]]
            if abs(a-b)>64*np.finfo(float).eps*max(1,abs(a),abs(b)):break
            last+=1
        out[order[first:last]]=(first+1+last)/2
        first=last
    return out

def ordering(pairs):
    a=ranks([i["raw_cosine_distance"] for i in pairs]);b=ranks([i["r1_distance"] for i in pairs])
    if a is None or b is None:return {"status":"undefined_zero_endpoint"}
    acc=Counter({"concordant":0,"discordant":0,"raw_only_ties":0,"r1_only_ties":0,"both_ties":0})
    for i,j in combinations(range(len(pairs)),2):
        s,t=np.sign(a[i]-a[j]),np.sign(b[i]-b[j])
        acc["both_ties" if s==t==0 else "raw_only_ties" if s==0 else "r1_only_ties" if t==0 else
            "concordant" if s==t else "discordant"]+=1
    centered=a-a.mean(); other=b-b.mean()
    denom=float(np.linalg.norm(centered)*np.linalg.norm(other))
    return {"raw_ranks":a.tolist(),"r1_ranks":b.tolist(),"counts":dict(acc),
            "spearman":float(centered@other)/denom if denom else None}

def summarize(pairs):
    totals={k:math.fsum(p[k] for p in pairs) for k in ("raw_sq","bin_sq","wire_sq","common_sq","angle_sq","r1_distance")}
    def ratio(num,den):
        return totals[num]/totals[den] if totals[den] else None
    def distribution(tag):
        a=[p[tag] for p in pairs if p[tag] is not None]
        return [min(a),statistics.median(a),max(a)] if a else None
    return {"n":len(pairs),"zero_raw":sum(not p["raw_sq"] for p in pairs),"zero_angle":sum(not p["angle_sq"] for p in pairs),
            "energy_sums":totals,"bin_share":ratio("bin_sq","raw_sq"),"wire_share":ratio("wire_sq","raw_sq"),
            "wire_of_bin":ratio("wire_sq","bin_sq"),"mean_of_wire":ratio("common_sq","wire_sq"),
            "gate_fraction":4*ratio("r1_distance","angle_sq") if totals["angle_sq"] else None,
            "distribution":{k:distribution(k) for k in ("bin_share","wire_share","gate_fraction","raw_cosine_distance","r1_distance","angle_norm","max_abs_wire_gap")}}

def witness(d):
    n=d//32
    x=np.zeros(d);x[0],x[1]=1,-1
    xp=x.copy();xp[[1,n]]=xp[[n,1]]
    a=components(x,-x);b=components(xp,-xp)
    assert a["wire_sq"]==0 and a["r1"]==1 and np.sum(xp)==np.sum(x)==0
    close(a["raw_sq"],b["raw_sq"]);close(a["raw_cosine_distance"],b["raw_cosine_distance"])
    close(b["r1"],math.cos(1/(n*math.sqrt(32)))**4)
    # The two centered unit contrasts lie respectively in the nullspace and wire space.
    z=np.zeros(d);z[:n]=1;z[n:2*n]=-1;z=np.tile(z[:4*n],8);z/=np.linalg.norm(z)
    u=x/np.linalg.norm(x);h=u-z;h/=np.linalg.norm(h)
    rotated=u-2*h*float(h@u)
    close(rotated,z);close(rotated.sum(),0)
    full=components(rotated,-rotated);close(full["wire_share"],1)
    return {"raw_width":d,"centered_permutation_same_cosine":a["raw_cosine_distance"],"null_r1":a["r1"],
            "permuted_r1":b["r1"],"centered_isometry_extremes":[0.,full["wire_share"]],"nullity":d-4}

def run():
    batches,arrays=authenticate()
    info={};aggregate={};full={}
    for role in ("student","teacher"):
        raw_by_panel={k:[] for k in PANELS};unit_by_panel={k:[] for k in PANELS};ranks_by_panel={k:[] for k in PANELS}
        for n,batch in batches.items():
            key=f"{n}/{role}";arr=arrays[n,role]
            norms=np.linalg.norm(arr,axis=1)
            assert np.all(norms>0)
            normed=arr/norms[:,None]
            f=read(REG+":"+FOLDER+f"fit-{n:03d}.json")
            old=f["precision"]["independent_fp64"][role+"_scores"]["r1"]
            adapter_angles=(arr.reshape(4,32,-1).mean(-1)/math.sqrt(32)).reshape(4,8,4).sum(1)
            close([adapter_angles[i]-adapter_angles[j] for i,j in PANELS["native"]],f["per_role_signed_angles_radians"][role],atol=2e-14)
            metrics={f"{i}{j}":components(arr[i],arr[j]) for i,j in PANELS["all_six"]}
            units={f"{i}{j}":components(normed[i],normed[j]) for i,j in PANELS["all_six"]}
            close([metrics[f"{i}{j}"]["r1"] for i,j in PANELS["native"]],old,atol=2e-14)
            for p in metrics:
                close(units[p]["raw_sq"],2*metrics[p]["raw_cosine_distance"],atol=3e-15)
            full[key]={"source_keys":batch["keys"],"raw_row_norms":norms.tolist(),"raw":metrics,"unit_rows":units}
            info[key]={}
            for panel,pairs in PANELS.items():
                g=[metrics[f"{i}{j}"] for i,j in pairs];u=[units[f"{i}{j}"] for i,j in pairs]
                rank=ordering(g)
                raw_by_panel[panel].extend(g);unit_by_panel[panel].extend(u);ranks_by_panel[panel].append(rank)
                info[key][panel]={"raw":summarize(g),"unit_rows":summarize(u),"rank":rank}
        aggregate[role]={}
        for panel in PANELS:
            counts=Counter()
            for v in ranks_by_panel[panel]:counts.update(v["counts"])
            aggregate[role][panel]={"raw":summarize(raw_by_panel[panel]),"unit_rows":summarize(unit_by_panel[panel]),
                      "within_window_rank_counts":dict(counts),"six_within_window_spearmans":[v["spearman"] for v in ranks_by_panel[panel]]}
    return {"source":git("rev-parse","HEAD").decode().strip(),"measured_utc":datetime.now(timezone.utc).isoformat(),
            "input_hashes":HASH,"panels":PANELS,"ratio_definition":"sums of energies, using native occurrence multiplicity",
            "summaries":aggregate,"batch_summaries":info,"pairs":full,"witnesses":[witness(v) for v in (384,768)],
            "archived_raw_rows":48,"distinct_model_forwards":0,"scores_or_optimizer_steps":0,"logical_cpu":6,"library_threads":1}

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("out",type=Path);p=parser.parse_args()
    psutil.Process().cpu_affinity([6])
    result=run()
    p.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    for role,by in result["summaries"].items():
        print(role,[(k,v["raw"]["wire_share"],v["raw"]["gate_fraction"],v["within_window_rank_counts"]) for k,v in by.items()])
