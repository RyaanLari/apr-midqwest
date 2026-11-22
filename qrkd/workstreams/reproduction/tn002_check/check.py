"""Independent four-qubit witness; integer amplitudes, exact rational elimination."""
from fractions import Fraction
from itertools import product
import json

N = 4
ROTATIONS = [(3,4,5), (5,12,13), (8,15,17), (7,24,25)]
BITS = list(product((0,1), repeat=N))


def number(bits):
    return sum(v << (len(bits)-1-k) for k,v in enumerate(bits))


def matrix_round(ring=False):
    mat = [[0]*len(BITS) for _ in BITS]
    for intermediate in BITS:
        output = []
        parity = 0
        for bit in intermediate:
            parity ^= bit
            output.append(parity)
        if ring:
            output[0] ^= output[-1]
        for i, source in enumerate(BITS):
            factor = 1
            for (a,b,_), u,v in zip(ROTATIONS, intermediate, source):
                factor *= ((a,-b),(b,a))[u][v]
            mat[number(output)][i] = factor
    return mat


def apply(mat, vector):
    return [sum(a*b for a,b in zip(row,vector)) for row in mat]


def cut_matrix(vector, c):
    stride = 2**(N-c)
    return [vector[i:i+stride] for i in range(0, len(vector),stride)]


def eliminate(data):
    a = [[Fraction(x) for x in row] for row in data]
    rank, determinant = 0, Fraction(1)
    for j in range(len(a[0])):
        pivot_row = next((i for i in range(rank,len(a)) if a[i][j]),None)
        if pivot_row is None:
            continue
        if pivot_row != rank:
            a[rank],a[pivot_row] = a[pivot_row],a[rank]
            determinant *= -1
        pivot = a[rank][j]
        determinant *= pivot
        for i in range(rank+1,len(a)):
            factor = a[i][j]/pivot
            a[i] = [x-factor*y for x,y in zip(a[i],a[rank])]
        rank += 1
    if len(a) != len(a[0]):
        return rank, None
    return rank, int(determinant) if rank==len(a) else 0


def describe(v):
    return {"integer_amplitudes":v, "ranks":[eliminate(cut_matrix(v,c))[0] for c in range(1,N)],
            "middle_determinant":eliminate(cut_matrix(v,2))[1]}


def compute():
    zero = [1]+[0]*15
    open_round = matrix_round()
    one = apply(open_round,zero)
    two = apply(open_round,one)
    ring = apply(matrix_round(ring=True),zero)
    links = [0]*16
    for u,v in product((0,1), repeat=2):
        links[number((u,v,u,v))]=1
    answer = {k:describe(v) for k,v in [("r0",zero),("open_r1",one),("open_r2",two),
                                        ("ring_r1",ring),("two_long_links",links)]}
    scale = 5*13*17*25
    for v, exact_norm in [(one,scale**2),(two,scale**4),(ring,scale**2),(links,4)]:
        assert sum(x*x for x in v) == exact_norm
    for r,key in enumerate(["r0","open_r1","open_r2"]):
        for c,rank in enumerate(answer[key]["ranks"],1):
            assert rank <= 2**min(r,c,N-c)
    assert answer["open_r2"]["middle_determinant"] != 0
    assert answer["ring_r1"]["middle_determinant"] != 0
    assert answer["two_long_links"]["middle_determinant"] == 1
    print(json.dumps({"n":N, "rotation_cos_half_sin_half_denominator":ROTATIONS,
                      "positive_scalar_per_round":scale,"cases":answer},indent=2))


if __name__ == "__main__":
    compute()
