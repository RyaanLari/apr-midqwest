"""Re-derive the real tied two-block fidelity estimator and rerun its maximum-dose failure."""
from verify import native, read, values, vectors
from pathlib import Path
import json
import sys
import numpy as np


def verify(store):
    rng=np.random.default_rng(709013)
    result={}
    for path in sorted((store/"shot001-s1").glob("audit-*-f2.json")):
        c=read(path);s,t,p,ys,yt,fd,scale=native(store,c)
        i,j=p.T; assert len(set(tuple(sorted(z)) for z in p.tolist()))==len(p)
        raw=np.repeat(s[:,None,:],2,axis=1)
        state=vectors(raw);R=256;q=65536
        empirical=np.zeros((R,len(p),2,4)); exact=np.zeros_like(fd)
        for block in (0,1):
            for axis in range(4):
                plus,minus=raw.copy(),raw.copy()
                plus[:,block,axis]+=np.pi/2;minus[:,block,axis]-=np.pi/2
                hi,lo=vectors(plus),vectors(minus)
                for e,(x,y) in enumerate(((i,j),(j,i))):
                    a=((hi[x]*state[y]).sum(1))**2;b=((lo[x]*state[y]).sum(1))**2
                    exact[:,e,axis]+=(a-b)/2
                    empirical[:,:,e,axis]+=(rng.binomial(q,np.clip(a,0,1),size=(R,len(p)))-rng.binomial(q,np.clip(b,0,1),size=(R,len(p))))/(2*q)
        difference=float(np.max(np.abs(exact-fd)))
        assert difference<2e-9
        norm=np.linalg.norm(exact.reshape(len(p),-1),axis=1)
        live=norm*scale>1e-8
        relative=np.linalg.norm((empirical-exact).reshape(R,len(p),-1),axis=2)[:,live]/norm[live]
        p95=float(np.quantile(relative,.95))
        result[c["cell"]]={"independent_p95_pair_grad_relative":p95,"pair_threshold_pass":p95<=.1,
                           "max_occurrence_shift_vs_tied_input_fd":difference}
        r=next(r for r in c["results"] if r["estimator"]=="independent" and r["model"]=="physical" and r["shots"]==q)
        assert bool(p95<=.1)==bool(r["pair_p95_relative_gradient"]<=.1)
    return result


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
