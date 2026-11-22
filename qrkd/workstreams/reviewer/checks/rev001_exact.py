"""Exact rational gate and cut witnesses for the REV-001 synthesis."""
from fractions import Fraction as F
from itertools import product
import json


def rotate(v,bit,gate):
    c,s=gate
    out=v.copy()
    stride=1<<bit
    for j in range(len(v)):
        if j&stride:
            continue
        k=j+stride
        out[j],out[k]=c*v[j]-s*v[k],s*v[j]+c*v[k]
    return out


def compose(g,h):
    c,s=g; a,b=h
    return c*a-s*b,s*a+c*b


def entangle(v,n,ascending=True):
    out=v.copy()
    order=list(range(n-1))
    for i in order if ascending else reversed(order):
        for row in range(len(v)):
            if row&(1<<i) and not row&(2<<i):
                paired=row+(2<<i)
                out[row],out[paired]=out[paired],out[row]
    return out


def state(g,n,depth,inside=True,last=True,asc=True):
    v=[F(1)]+[F(0)]*((1<<n)-1)
    for layer in range(depth):
        for j,gate in enumerate(g):
            v=rotate(v,j%n,gate)
        if (layer==depth-1 and last) or (layer<depth-1 and inside):
            v=entangle(v,n,asc)
    return v


def overlap(v,w):
    return sum(a*b for a,b in zip(v,w))**2


def reduced(v):
    return [sum(x*y for x,y in zip(v[i::2],v[j::2])) for i in (0,1) for j in (0,1)]


def main():
    gates=[(F(3,5),F(4,5)),(F(5,13),F(-12,13)),(F(8,17),F(15,17))]
    a=[gates[i] for i in (0,2,0,1,2,1)]
    b=[gates[i] for i in (2,1,1,0,0,2)]
    n=3
    grouped=[compose(a[q],a[q+n]) for q in range(n)]
    for d in (1,2):
        assert state(a,n,d)==state(grouped,n,d)
        assert overlap(state(a,n,d),state(b,n,d))==overlap(state(a,n,d,last=False),state(b,n,d,last=False))
    full=overlap(state(a,n,2),state(b,n,2))
    removed=overlap(state(a,n,2,inside=False),state(b,n,2,inside=False))
    reverse=overlap(state(a,n,2,asc=False),state(b,n,2,asc=False))
    assert full!=removed and full!=reverse
    red=reduced(state(a,n,1));pre=reduced(state(a,n,1,last=False))
    assert sum(v*v for v in red)!=sum(v*v for v in pre)
    ranks={}
    for n in (2,4,6,8,10,12):
        # Unnormalized exact coefficient matrix. The input places |+> on
        # even wires and |0> on odd wires. Post-ladder adjacent output bits
        # form Bell pairs because each odd input bit is identically zero.
        support=[]
        for even in product((0,1),repeat=n//2):
            x=[a for bit in even for a in (bit,0)]
            for i in range(n-1):
                x[i+1]^=x[i]
            support.append(x)
        mat={tuple(x[::2]):tuple(x[1::2]) for x in support}
        assert len(mat)==2**(n//2) and all(left==right for left,right in mat.items())
        contiguous=[]
        for cut in range(1,n):
            row_support={}
            for x in support:
                row_support.setdefault(tuple(x[:cut]),set()).add(tuple(x[cut:]))
            distinct=set(map(frozenset,row_support.values()))
            # Distinct rows have disjoint supports and hence are independent.
            assert all(not(a&b) for a in distinct for b in distinct if a is not b)
            contiguous.append(len(distinct))
        assert max(contiguous)==2
        ranks[n]={"contiguous":contiguous,"interleaved":len(mat)}
    teacher=[(F(4,5),F(-3,5)),(F(1),F(0)),(F(4,5),F(3,5))]
    student=[(a,-b) for a,b in teacher]
    assert [[overlap(x,y) for x in teacher] for y in teacher]==[[overlap(x,y) for x in student] for y in student]
    head=lambda v:(v[0]+v[1])**2/2
    mse=sum((head(x)-head(y))**2 for x,y in zip(teacher,student))/3
    assert mse==F(384,625)
    print(json.dumps({"full_r2":str(full),"r2_interior_removed":str(removed),
        "r2_reverse_ladder":str(reverse),"projected_before_after_purity":[str(sum(v*v for v in x)) for x in (pre,red)],
        "path_bell_witness":ranks,"three_point_identical_gram_readout_mse":str(mse)},indent=2))


if __name__=="__main__":
    main()
