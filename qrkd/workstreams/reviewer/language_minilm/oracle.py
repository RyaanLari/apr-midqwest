"""Direct causal relation KL and the adjoint of the projected student Q/K/V values."""
from math import fsum, sqrt
import numpy as np


EDGES = ((0, 1), (1, 2), (0, 1), (2, 3))


def log_weights(vector):
    pivot = max(vector)
    shifted = vector - pivot
    return shifted - np.log(np.exp(shifted).sum())


def row_oracle(student, teacher, *, heads=12, edges=EDGES, causal=True, diagonal=True):
    """Arguments are sorted distinct predictor rows shaped [anchors, 3 * width]."""
    n = student.shape[0]
    assert teacher.shape[0] == n
    sx = np.asarray(student, dtype=np.float64).reshape(n, 3, heads, -1)
    tx = np.asarray(teacher, dtype=np.float64).reshape(n, 3, heads, -1)
    query = [max(i, j) for i, j in edges if max(i, j) < n]
    query = [q for q in query if q > 0]
    grad = np.zeros_like(sx)
    if not query:
        return 0., grad.reshape(student.shape), []
    rows = []
    for q in query:
        allowed = list(range(q+1 if causal else n))
        for role in range(3):
            source_role = role if diagonal else (role+1)%3
            for head in range(heads):
                s, t = sx[:,role,head], tx[:,source_role,head]
                log_s = log_weights(np.array([np.dot(s[q],s[k])/sqrt(s.shape[1]) for k in allowed]))
                log_t = log_weights(np.array([np.dot(t[q],t[k])/sqrt(t.shape[1]) for k in allowed]))
                prob_t = np.exp(log_t)
                rows.append(float(np.dot(prob_t,log_t-log_s)))
                dl = (np.exp(log_s)-prob_t)/sqrt(s.shape[1])
                for j, k in enumerate(allowed):
                    grad[q,role,head] += dl[j]*s[k]
                    grad[k,role,head] += dl[j]*s[q]
    denom = len(query)*3*heads
    return fsum(rows)/denom, (grad/denom).reshape(student.shape), query


def fixtures():
    rng = np.random.default_rng(372091)
    s,t = rng.normal(size=(4,3*24)),rng.normal(size=(4,3*36))
    value, gradient, queries = row_oracle(s,t)
    assert queries == [1,2,1,3]
    err = 0.
    eps = 2.e-6
    # Every projected coordinate and several one-sided eligibility cases.
    for i in range(s.size):
        plus, minus = s.copy(), s.copy()
        plus.flat[i] += eps
        minus.flat[i] -= eps
        fd = (row_oracle(plus,t)[0]-row_oracle(minus,t)[0])/(2*eps)
        err = max(err,abs(gradient.flat[i]-fd))
    assert err < 1e-7
    for k, expected in ((1,[]),(2,[1,1]),(3,[1,2,1])):
        result = row_oracle(s[:k],t[:k])
        assert result[2] == expected
        if k == 1:
            assert result[0] == 0 and not result[1].any()
    same, g_same, _=row_oracle(s,s)
    assert abs(same) < 1e-14 and np.max(np.abs(g_same)) < 1e-14
    controls = {"future_keys":row_oracle(s,t,causal=False)[0],
                "mismatched_teacher_projection":row_oracle(s,t,diagonal=False)[0],
                "reverse_kl":row_oracle(t,s)[0],
                "drop_repeat":row_oracle(s,t,edges=((0,1),(1,2),(2,3)))[0]}
    assert min(abs(v-value) for v in controls.values()) > 1e-4
    return {"fixture_seed":372091,"raw_mean":value,"coordinate_count":int(s.size),
            "max_fd_abs":err,"query_occurrences":queries,"fault_scalars":controls,"signed_grad_l2":float(np.linalg.norm(gradient))}


if __name__ == "__main__":
    import json
    print(json.dumps(fixtures(),indent=2))
