"""Independent product-state and explicit 16-amplitude checks on four real WikiText taps."""
from hashlib import sha256
from io import BytesIO
import json
import math
import subprocess
import sys
import numpy as np
SAMPLE="a68f9abf3dde6f59ff1ceb656414fce697c15443"
FOLDER="workstreams/tensor_networks/milestone1/"
EDGES=[(0,1),(1,2),(0,1),(2,3)]
def angles(x):
    return x.reshape(4,32,-1).mean(axis=2).reshape(4,8,4).sum(axis=1)/math.sqrt(32)
def product(x,edges):
    z=angles(x)
    return np.array([np.prod(np.cos((z[i]-z[j])/2)**2) for i,j in edges])
def direct(x,edges):
    v=[]
    for theta in angles(x):
        ket=[1.]
        for a in theta:ket=np.kron([np.cos(a/2),np.sin(a/2)],ket)
        # Explicit ascending CNOT staircase on little-endian amplitudes.
        for q in range(3):
            perm=[k^(((k>>q)&1)<<(q+1)) for k in range(16)]
            ket=ket[perm]
        v.append(ket)
    return np.array([np.dot(v[i],v[j])**2 for i,j in edges])
def derivative(x,edges,weights):
    z=angles(x);a=np.zeros_like(z)
    for (i,j),w in zip(edges,weights):
        d=z[i]-z[j];v=np.cos(d/2)**2
        dk=np.array([-.5*np.sin(d[b])*np.prod(np.delete(v,b)) for b in range(4)])
        a[i]+=w*dk;a[j]-=w*dk
    b=x.shape[1]//32
    return np.repeat(np.tile(a,(1,8)),b,axis=1)/(b*math.sqrt(32))
def main():
    raw=subprocess.check_output(["git","show",SAMPLE+":"+FOLDER+"fit_hidden.npz"])
    assert sha256(raw).hexdigest()=="508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7"
    e=json.loads(subprocess.check_output(["git","show",SAMPLE+":"+FOLDER+"evidence.json"]))
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        st=z["student"].astype(np.float64);te=z["teacher"].astype(np.float64)
    assert st.shape==(4,384) and te.shape==(4,768)
    ks=product(st,EDGES);kt=product(te,EDGES);vs=direct(st,EDGES);vt=direct(te,EDGES)
    assert ks[0]==ks[2] and kt[0]==kt[2]
    assert max(np.max(abs(ks-vs)),np.max(abs(kt-vt)))<1e-11
    signed=np.linspace(-.7,.9,4);sg=derivative(st,EDGES,signed)
    r=ks-kt;g=derivative(st,EDGES,.025*np.clip(r,-1.,1.)/len(EDGES))
    gt=derivative(te,EDGES,-.025*np.clip(r,-1.,1.)/len(EDGES))
    def huber(x,t,edges):
        xt=direct(x,edges)-direct(t,edges)
        return .025*np.where(np.abs(xt)<=1,.5*xt**2,np.abs(xt)-.5).mean()
    direction=np.cos(np.arange(st.size)*.51).reshape(st.shape);direction/=np.linalg.norm(direction)
    # Use an antialigned repeated edge and an independently chosen native raw coordinate.
    rawd=[]
    for i in range(4):
        which=np.argmax(np.abs(g[i]));v=np.zeros_like(st);v[i,which]=1
        fd=(huber(st+1e-4*v,te,EDGES)-huber(st-1e-4*v,te,EDGES))/(2e-4)
        rawd.append({"row":i,"coordinate":int(which),"ad":g[i,which],"fd":fd})
    de=1e-4;fd=(huber(st+de*direction,te,EDGES)-huber(st-de*direction,te,EDGES))/(2*de)
    signed_fd=(direct(st+de*direction,EDGES)-direct(st-de*direction,EDGES))@signed/(2*de)
    assert abs(fd-np.sum(g*direction))<1e-10 and max(abs(q["fd"]-q["ad"]) for q in rawd)<1e-10
    assert abs(signed_fd-np.sum(sg*direction))<1e-10 and np.linalg.norm(g)>0
    dropped=huber(st,te,[(0,1),(1,2),(2,3)])
    permuted=huber(st,te[[1,0,2,3]],EDGES)
    base=huber(st,te,EDGES)
    assert abs(dropped-base)>1e-14 and abs(permuted-base)>1e-14
    return {"sample":SAMPLE,"sample_sha256":sha256(raw).hexdigest(),"sample_window":e["window"],"pairs":EDGES,"raw_student_shape":list(st.shape),"raw_teacher_shape":list(te.shape),"student":ks.tolist(),"teacher":kt.tolist(),"scaled_huber":base,"scaled_huber_student_gradient_norm":float(np.linalg.norm(g)),"teacher_sensitivity_if_unfrozen":float(np.linalg.norm(gt)),"mathematical_teacher_training_adjoint":0,"deduplicated_pair_loss":dropped,"swapped_teacher_loss":permuted,"signed_vjp_direction":float(np.sum(sg*direction)),"independent_dense_fd":signed_fd,"huber_student_direction":float(np.sum(g*direction)),"huber_dense_fd":fd,"four_native_partials":rawd,"maximum_value_error":float(max(np.max(abs(ks-vs)),np.max(abs(kt-vt)))),"scope":"Actual public-token CPU FP32 model taps re-extracted with matching initialization, reconstructed in FP64. Original CUDA hidden bytes absent."}
if __name__=="__main__":print(json.dumps(main(),indent=2))
