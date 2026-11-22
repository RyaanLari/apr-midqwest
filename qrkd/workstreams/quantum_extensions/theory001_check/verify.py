"""Exact finite-population QRKD counterexamples. Stdlib rational arithmetic only."""
import json
from fractions import Fraction as F


def rho(h):
    """Real pure qubit with Bloch pair (x,z)."""
    x, z = map(F, h)
    assert x*x + z*z == 1
    return (((1+z)/2, x/2), (x/2, (1-z)/2))


def hs(a, b):
    return sum(x*y for r, s in zip(a, b) for x, y in zip(r, s))


def tensor(a, b):
    return tuple(tuple(x*y for x in row for y in subrow) for row in a for subrow in b)


def gram(states):
    return [[hs(a,b) for b in states] for a in states]


def sq_distance(h, k):
    return sum((F(a)-F(b))**2 for a,b in zip(h,k))


def mean(values):
    return sum(values, F(0)) / len(values)


def output():
    square = [(1,0), (0,1), (-1,0), (0,-1)]
    rotated = [(-x,z) for x,z in square]
    t, s = [rho(h) for h in square], [rho(h) for h in rotated]
    assert gram(t)==gram(s)
    assert all(sq_distance(square[i],square[j])==sq_distance(rotated[i],rotated[j])
               for i in range(4) for j in range(4))
    assert all(sq_distance(h,k)==2*(hs(rho(h),rho(h))+hs(rho(k),rho(k))-2*hs(rho(h),rho(k)))
               for h in square for k in square)
    mx=rho((1,0))
    loss_h=mean([sq_distance(h,k) for h,k in zip(square,rotated)])
    loss_y=mean([(hs(mx,a)-hs(mx,b))**2 for a,b in zip(t,s)])
    assert (loss_h,loss_y)==(2,F(1,2))

    zplus,zminus,xplus=rho((0,1)),rho((0,-1)),rho((1,0))
    full_t=[tensor(zplus,zplus),tensor(xplus,zplus)]
    full_s=[tensor(zplus,zplus),tensor(xplus,zminus)]
    def first_reduced(mat):
        return tuple(tuple(sum(mat[2*i+k][2*j+k] for k in (0,1)) for j in (0,1))
                     for i in (0,1))
    assert gram(list(map(first_reduced,full_t)))==gram(list(map(first_reduced,full_s)))
    assert (gram(full_t)[0][1],gram(full_s)[0][1])==(F(1,2),0)

    common=[rho((F(3,5),F(4,5))),zplus]
    gt=gram(common+[rho((F(4,5),F(3,5)))])
    gs=gram(common+[rho((F(-4,5),F(3,5)))])
    assert (gt[0][1],gt[1][2])==(gs[0][1],gs[1][2])==(F(9,10),F(4,5))
    assert (gt[0][2],gs[0][2])==(F(49,50),F(1,2))

    q=F(1,3)
    amp_plus=[[F(1),q,q],[q,F(1),q],[q,q,F(1)]]
    amp_minus=[[F(1),q,-q],[q,F(1),q],[-q,q,F(1)]]
    # A positive diagonal-dominance margin establishes a positive definite real Gram.
    assert min(a[i][i]-sum(abs(v) for j,v in enumerate(a[i]) if i!=j)
               for a in (amp_plus,amp_minus) for i in range(3))==F(1,3)
    assert [[c*c for c in r] for r in amp_plus]==[[c*c for c in r] for r in amp_minus]
    triple=[m[0][1]*m[1][2]*m[2][0] for m in (amp_plus,amp_minus)]
    assert triple==[F(1,27),F(-1,27)]
    return {"domain_size":4,"relation_sse":0,"classical_feature_mse":str(loss_h),
            "fixed_measurement_probability_mse":str(loss_y),
            "teacher_probabilities":[str(hs(mx,a)) for a in t],"student_probabilities":[str(hs(mx,b)) for b in s],
            "projected_equal_but_global_pair":[str(gram(full_t)[0][1]),str(gram(full_s)[0][1])],
            "sampled_path_edges":[str(gt[0][1]),str(gt[1][2])],"missing_pair":[str(gt[0][2]),str(gs[0][2])],
            "amplitude_gram_positive_margin":"1/3","same_full_fidelity_different_triple":list(map(str,triple))}


if __name__=="__main__":
    print(json.dumps(output(),indent=2))
