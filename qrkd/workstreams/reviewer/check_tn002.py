"""Exact independent coefficient and Schmidt-rank witnesses for TN-002."""
from itertools import permutations, product
from math import prod
import json
import subprocess

REF="273f515b7b19e23c8b9870f2338e5176452173c1"


def apply_word(n,r,strip=False):
    bits=list(product((0,1),repeat=n))
    ps,qs=range(1,n+1),range(2,n+2)
    state=[int(not any(x)) for x in bits]
    for t in range(r):
        out=[]
        for y in bits:
            # Inverse chronological staircase converts prefix parity to raw bits.
            before=y if strip and t==r-1 else tuple(y[i]^(y[i-1] if i else 0) for i in range(n))
            weights=[]
            for x in bits:
                weights.append(prod(q if a==b else (p if a else -p)
                                    for a,b,p,q in zip(before,x,ps,qs)))
            out.append(sum(a*b for a,b in zip(weights,state)))
        state=out
    return state


def split(v,k):
    columns=len(v)//(2**k)
    return [v[i:i+columns] for i in range(0,len(v),columns)]


def mod_rank(a,p):
    a=[[x%p for x in row] for row in a]
    row=0
    for col in range(len(a[0])):
        pivot=next((i for i in range(row,len(a)) if a[i][col]),None)
        if pivot is None:continue
        a[pivot],a[row]=a[row],a[pivot]
        iv=pow(a[row][col],-1,p)
        for i in range(row+1,len(a)):
            f=a[i][col]*iv
            a[i]=[(v-f*u)%p for v,u in zip(a[i],a[row])]
        row+=1
        if row==len(a):break
    return row


def determinant(a):
    n=len(a)
    return sum((-1)**sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))*
               prod(a[i][p[i]] for i in range(n)) for p in permutations(range(n)))


def main():
    cases={}
    for r in (0,1,2,3):
        for strip in ((False,) if not r else (False,True)):
            state=apply_word(6,r,strip)
            ranks=[mod_rank(split(state,k),103) for k in range(1,6)]
            upper=[2**min(k,6-k,r-int(strip)) for k in range(1,6)]
            assert ranks==upper  # modular lower bounds meet analytic upper bounds
            cases[f"r{r}_strip{int(strip)}"]=ranks
    middle=split(apply_word(6,3),3)
    cert=json.loads(subprocess.check_output(["git","show",REF+":workstreams/tensor_networks/tn002/determinant.json"]))
    det=determinant(middle)
    assert middle==cert["middle_cut_unnormalized_integer_matrix"]
    assert det==int(cert["determinant_decimal"]) and det%103==81 and det%101==0
    return {"n":6,"ranks_certified_by_mod103_plus_upper_bounds":cases,"middle_determinant":str(det),
            "det_mod103":det%103,"det_mod101":det%101,"permutations_in_determinant":40320}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
