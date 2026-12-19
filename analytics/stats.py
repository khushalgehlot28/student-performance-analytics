"""Descriptive statistics and Pearson correlation, from scratch (stdlib only)."""
from __future__ import annotations
import math

def _check(xs):
    xs = list(xs)
    if not xs: raise ValueError("At least one value is required")
    return xs

def mean(xs) -> float:
    xs = _check(xs); return sum(xs) / len(xs)

def median(xs) -> float:
    xs = sorted(_check(xs)); n = len(xs); mid = n // 2
    return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2

def variance(xs, sample: bool = False) -> float:
    xs = _check(xs)
    if sample and len(xs) < 2: raise ValueError("Sample variance needs >= 2 values")
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1 if sample else len(xs))

def std(xs, sample: bool = False) -> float:
    return math.sqrt(variance(xs, sample=sample))

def describe(xs) -> dict:
    xs = _check(xs)
    return {"count": len(xs), "mean": round(mean(xs), 4), "median": round(median(xs), 4),
            "std": round(std(xs), 4), "min": min(xs), "max": max(xs)}

def pearson(xs, ys) -> float:
    """Pearson correlation coefficient in [-1, 1]; 0.0 if either side is constant."""
    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Correlation needs two equal-length series of >= 2 values")
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return 0.0 if den == 0 else num / den

def histogram(xs, bins: int = 5) -> list[dict]:
    xs = _check(xs)
    if bins < 1: raise ValueError("bins must be >= 1")
    lo, hi = min(xs), max(xs)
    if lo == hi: return [{"range": f"{lo:g}-{hi:g}", "count": len(xs)}]
    width = (hi - lo) / bins
    counts = [0] * bins
    for x in xs:
        counts[min(int((x - lo) / width), bins - 1)] += 1
    return [{"range": f"{lo + i*width:.1f}-{lo + (i+1)*width:.1f}", "count": c}
            for i, c in enumerate(counts)]

def group_means(rows: list[dict], group_key: str, value_key: str) -> dict:
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(str(row[group_key]), []).append(float(row[value_key]))
    return {g: {"count": len(v), "mean": round(mean(v), 4)}
            for g, v in sorted(groups.items())}
