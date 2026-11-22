"""Train-only centering, validation-only selection, reserved prediction from fixed heads."""
import numpy as np


def fit_grid(train, validation, target, mode, lambdas):
    """Return all validation predictions and fitted heads. No reserved inputs enter this API."""
    n = len(target)
    avg = target.mean()
    centered_y = target - avg
    mu = train.mean(axis=0)
    if mode == "landmarks":
        x = train - mu
        scale = np.sqrt(np.mean(np.sum(x*x, axis=1)))
        x = x / scale
        u, s, vh = np.linalg.svd(x, full_matrices=False)
        result = []
        for ridge in lambdas:
            w = vh.T @ ((s / (s*s + n*ridge)) * (u.T @ centered_y))
            head = {"mode": mode, "mean": mu, "scale": scale, "w": w, "intercept": avg}
            result.append((predict(validation, head), head))
        return result
    centered = train - mu[None, :] - mu[:, None] + mu.mean()
    scale = np.trace(centered) / n
    eigen, basis = np.linalg.eigh(centered / scale)
    eigen = np.maximum(eigen, 0)
    projected = basis.T @ centered_y
    result = []
    for ridge in lambdas:
        w = basis @ (projected / (eigen + n*ridge))
        head = {"mode": mode, "mean": mu, "scale": scale, "w": w, "intercept": avg}
        result.append((predict(validation, head), head))
    return result


def predict(matrix, head):
    centered = matrix - head["mean"]
    if head["mode"] == "train_kernel":
        centered = centered - matrix.mean(axis=1, keepdims=True) + head["mean"].mean()
    return (centered / head["scale"]) @ head["w"] + head["intercept"]


def sweep(train, validation, y, v, lambdas):
    """Compute all six validation scores, with a stable first-minimum tie rule."""
    records, heads = [], []
    for mode in ("landmarks", "train_kernel"):
        for ridge, (pred, head) in zip(lambdas, fit_grid(train[mode], validation[mode], y, mode, lambdas)):
            score = float(np.sqrt(np.mean((pred - v)**2)))
            records.append({"mode": mode, "lambda": ridge, "validation_rmse": score})
            heads.append(head)
    best = min(range(len(records)), key=lambda i: records[i]["validation_rmse"])
    return records, heads, best


def head_gradient_check(train_landmarks, target):
    x = train_landmarks - train_landmarks.mean(axis=0)
    x /= np.sqrt(np.mean(np.sum(x*x, axis=1)))
    y = target - target.mean()
    d = np.arange(1, x.shape[1] + 1, dtype=float)
    d /= np.linalg.norm(d)
    grad = -2 * x.T @ y / len(y)
    step = 1e-5
    def objective(w):
        return np.mean((x @ w - y)**2)
    finite = (objective(step*d) - objective(-step*d)) / (2*step)
    assert abs(grad @ d - finite) < 1e-8 and np.linalg.norm(grad) > 1e-8
    assert objective(-0.25*grad) < objective(np.zeros_like(grad))
    return [float(grad @ d), float(finite)]
