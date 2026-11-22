"""Independent TN-001 basis enumeration, using prefix parity for the staircase."""
import itertools
import json
import numpy as np


def rotate(angle):
    c, s = np.cos(angle/2), np.sin(angle/2)
    return np.array([[c, -s], [s, c]])


def word(raw, r=1, drop_inner=False, reversed_order=False):
    layers, n = raw.shape
    basis = list(itertools.product((0, 1), repeat=n))
    rotations = []
    for q in range(n):
        local = np.eye(2)
        for layer in range(layers):
            local = rotate(raw[layer, q]) @ local
        rotations.append(local)
    local_matrix = np.array([[np.prod([rotations[q][i[q],j[q]] for q in range(n)])
                              for j in basis] for i in basis])
    # Ascending CNOTs send bits to their prefix parity. Reversing gate time
    # gives y_q=x_{q-1} XOR x_q because the control is still its initial bit.
    perm = [basis.index(tuple(x[0] if q==0 else (x[q-1]^x[q] if reversed_order else sum(x[:q+1])%2)
                             for q in range(n))) for x in basis]
    e = np.eye(len(basis))[:,np.argsort(perm)].T
    # e maps input column x to the unique output row perm[x].
    assert all(e[p,i]==1 for i,p in enumerate(perm))
    state = np.eye(len(basis))[:,0]
    for k in range(r):
        state = local_matrix @ state
        if k==r-1 or not drop_inner:
            state = e @ state
    return state


def fid(x,y,r=1,**kwargs):
    # Analytic continuation from real amplitudes for complex-step derivatives.
    return (word(x,r,**kwargs) @ word(y,r,**kwargs))**2


def proj(x,y):
    a,b = word(x).reshape(2,-1),word(y).reshape(2,-1)
    return np.trace((a@a.T) @ (b@b.T))


def check():
    rng = np.random.default_rng(2773)
    errors, broken, gradient_diffs = [], [], []
    for n in [1,2,3,4]:
        x,y = [rng.uniform(-1.5,1.5,(3,n)) for _ in range(2)]
        a,b = x.sum(axis=0),y.sum(axis=0)
        factors = np.cos((a-b)/2)**2
        errors.append(abs(fid(x,y)-np.prod(factors)))
        pq = (1+np.cos(a[0])*np.cos(b[0])+np.sin(a[0])*np.sin(b[0])*
              (np.sin(a[1])*np.sin(b[1]) if n>1 else 1))/2
        errors.append(abs(proj(x,y)-pq))
        du = np.zeros_like(x)
        du[0,0],du[2,0]=0.57,-0.57
        for r in [1,2]:
            errors.extend([np.max(abs(word(x,r)-word(x+du,r))),abs(fid(x,y,r)-fid(x+du,y,r))])
            ybreak=y.copy()
            ybreak[1,0]+=0.37
            broken.append(float(abs(fid(x,y,r)-fid(x,ybreak,r))))
            shifted=x.copy()
            shifted[0,0]+=2*np.pi
            errors.append(np.max(abs(word(shifted,r)-(-1)**r*word(x,r))))
            derivatives=np.zeros_like(x)
            for idx in np.ndindex(x.shape):
                pert=x.astype(complex)
                pert[idx]+=1e-25j
                derivatives[idx]=fid(pert,y,r).imag/1e-25
            gradient_diffs.append(np.max(abs(derivatives-derivatives[0])))
            if r==1:
                analytic=np.array([-0.5*np.sin(a[q]-b[q])*np.prod(np.delete(factors,q)) for q in range(n)])
                errors.append(np.max(abs(derivatives-analytic)))
    # One repetition at control=pi/2, target=0 produces a Bell state.
    zero=np.zeros((1,2))
    b=np.array([[np.pi/2,0.]])
    discriminator=[float(fid(zero,b)),float(fid(zero,b,2)),float(fid(zero,b,2,drop_inner=True)),
                   float(proj(b,b))]
    assert np.allclose(discriminator,[0.5,0.25,0.,0.5],rtol=0,atol=1e-13)
    # The matrix E above fixes |0>; exchanging entire ER and RE words changes
    # a common boundary E only. Internal staircase reversal can be observed.
    order=abs(fid(x,y,2)-fid(x,y,2,reversed_order=True))
    assert order>1e-6 and min(broken)>1e-6
    assert max(errors+gradient_diffs)<3e-13
    return dict(max_forward_or_closed_derivative_error=float(max(errors)),max_intra_wire_partial_disagreement=float(max(gradient_diffs)),
                min_sum_breaking_pair_change=min(broken),r2_chronology_change=float(order),
                exact_discriminator=discriminator,n=[1,2,3,4],r=[1,2],layers=3,seed=2773,numpy=np.__version__)


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
