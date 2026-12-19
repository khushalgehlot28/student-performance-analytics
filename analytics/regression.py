"""Linear regression from scratch: simple (closed form) and multiple
(normal equation solved by Gaussian elimination), plus MAE/RMSE/R2."""
from __future__ import annotations
import math
from .stats import mean

def simple_linear_regression(xs, ys) -> dict:
    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Need two equal-length series of >= 2 values")
    mx, my = mean(xs), mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0: raise ValueError("x values are constant; slope is undefined")
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return {"slope": slope, "intercept": my - slope * mx}

def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(vector)
    aug = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix: features are collinear/constant")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for row in range(col + 1, n):
            factor = aug[row][col] / aug[col][col]
            for c in range(col, n + 1):
                aug[row][c] -= factor * aug[col][c]
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        out[i] = (aug[i][n] - sum(aug[i][j] * out[j] for j in range(i + 1, n))) / aug[i][i]
    return out

def multiple_linear_regression(features: list[list[float]], targets) -> dict:
    """features: one row per sample (no intercept column; it is added)."""
    targets = list(targets)
    if not features or len(features) != len(targets):
        raise ValueError("features/targets length mismatch")
    width = len(features[0])
    if any(len(r) != width for r in features):
        raise ValueError("All feature rows must have the same width")
    if len(features) <= width:
        raise ValueError("Need more samples than features")
    design = [[1.0] + [float(v) for v in row] for row in features]
    p = width + 1
    xtx = [[sum(d[i] * d[j] for d in design) for j in range(p)] for i in range(p)]
    xty = [sum(d[i] * y for d, y in zip(design, targets)) for i in range(p)]
    beta = _solve(xtx, xty)
    return {"intercept": beta[0], "coefficients": beta[1:]}

def predict(model: dict, feature_rows: list[list[float]]) -> list[float]:
    return [model["intercept"] + sum(c * float(v) for c, v in zip(model["coefficients"], row))
            for row in feature_rows]

def metrics(actual, predicted) -> dict:
    actual, predicted = list(actual), list(predicted)
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual/predicted must be non-empty and equal length")
    errors = [a - p for a, p in zip(actual, predicted)]
    mae = mean([abs(e) for e in errors])
    rmse = math.sqrt(mean([e ** 2 for e in errors]))
    ss_res = sum(e ** 2 for e in errors)
    ss_tot = sum((a - mean(actual)) ** 2 for a in actual)
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}
