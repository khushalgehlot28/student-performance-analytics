"""Analysis pipeline + self-contained HTML report with inline SVG charts."""
from __future__ import annotations
import html
from .regression import metrics, multiple_linear_regression, predict, simple_linear_regression
from .stats import describe, group_means, histogram, pearson

FEATURES = ["study_hours_per_day", "attendance_percent", "previous_score",
            "sleep_hours", "extracurricular_yes"]

def feature_rows(rows: list[dict]) -> list[list[float]]:
    return [[r["study_hours_per_day"], r["attendance_percent"], r["previous_score"],
             r["sleep_hours"], 1.0 if r["extracurricular"] == "yes" else 0.0]
            for r in rows]

def analyze(rows: list[dict]) -> dict:
    y = [r["final_score"] for r in rows]
    numeric = ["study_hours_per_day", "attendance_percent", "previous_score",
               "sleep_hours", "final_score"]
    model = multiple_linear_regression(feature_rows(rows), y)
    # Deterministic 80/20 split (every 5th row is test) for honest metrics.
    test_idx = [i for i in range(len(rows)) if i % 5 == 4]
    train_idx = [i for i in range(len(rows)) if i % 5 != 4]
    split_model = multiple_linear_regression(
        [feature_rows(rows)[i] for i in train_idx], [y[i] for i in train_idx])
    test_pred = predict(split_model, [feature_rows(rows)[i] for i in test_idx])
    return {
        "dataset": {"students": len(rows), "note": "Fictional sample data (seed 42)."},
        "descriptive_statistics": {c: describe([r[c] for r in rows]) for c in numeric},
        "final_score_distribution": histogram(y, bins=5),
        "correlations_with_final_score": {
            c: round(pearson([r[c] for r in rows], y), 4) for c in numeric[:-1]},
        "group_comparison_extracurricular": group_means(rows, "extracurricular", "final_score"),
        "simple_regression_study_hours": {
            k: round(v, 4) for k, v in simple_linear_regression(
                [r["study_hours_per_day"] for r in rows], y).items()},
        "multiple_regression": {
            "features": FEATURES, "intercept": round(model["intercept"], 4),
            "coefficients": [round(c, 4) for c in model["coefficients"]],
            "train_metrics_all_data": metrics(y, predict(model, feature_rows(rows))),
            "test_metrics_80_20_split": metrics([y[i] for i in test_idx], test_pred),
        },
    }

def _scatter_svg(rows: list[dict], w: int = 640, h: int = 360) -> str:
    xs = [r["study_hours_per_day"] for r in rows]; ys = [r["final_score"] for r in rows]
    x0, x1, y0, y1, pad = min(xs), max(xs), 0, 100, 42
    px = lambda x: pad + (x - x0) / (x1 - x0 or 1) * (w - 2 * pad)
    py = lambda y: h - pad - (y - y0) / (y1 - y0) * (h - 2 * pad)
    dots = "".join(f"<circle cx='{px(x):.1f}' cy='{py(y):.1f}' r='3.5' fill='#3157d5' opacity='.65'/>"
                   for x, y in zip(xs, ys))
    reg = simple_linear_regression(xs, ys)
    line = (f"<line x1='{px(x0):.1f}' y1='{py(reg['intercept'] + reg['slope']*x0):.1f}' "
            f"x2='{px(x1):.1f}' y2='{py(reg['intercept'] + reg['slope']*x1):.1f}' "
            "stroke='#b3261e' stroke-width='2'/>")
    return (f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='Scatter plot of study hours versus final score' "
            f"style='width:100%;height:auto;background:#fff'>{line}{dots}"
            f"<text x='{w/2}' y='{h-8}' text-anchor='middle'>Study hours per day</text>"
            f"<text x='14' y='{h/2}' transform='rotate(-90 14 {h/2})' text-anchor='middle'>Final score</text></svg>")

def _bar_svg(dist: list[dict], w: int = 640, h: int = 300) -> str:
    top = max(d["count"] for d in dist) or 1
    bw = (w - 80) / len(dist)
    bars = ""
    for i, d in enumerate(dist):
        bh = d["count"] / top * (h - 80); x = 40 + i * bw; y = h - 45 - bh
        bars += (f"<rect x='{x+6:.1f}' y='{y:.1f}' width='{bw-12:.1f}' height='{bh:.1f}' fill='#3157d5'/>"
                 f"<text x='{x+bw/2:.1f}' y='{y-6:.1f}' text-anchor='middle'>{d['count']}</text>"
                 f"<text x='{x+bw/2:.1f}' y='{h-22}' text-anchor='middle' font-size='12'>{html.escape(d['range'])}</text>")
    return (f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='Histogram of final scores' "
            f"style='width:100%;height:auto;background:#fff'>{bars}</svg>")

CSS = """*{box-sizing:border-box}body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f6fb;color:#17233b}
main{max-width:960px;margin:auto;padding:24px}h1{margin-bottom:4px}.sub{color:#5a6a85}
section{background:#fff;border:1px solid #dde4f0;border-radius:12px;padding:18px;margin:16px 0}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:560px}
th,td{padding:8px 10px;border-bottom:1px solid #edf0f6;text-align:left}th{background:#eef2fb}"""

def render_html(rows: list[dict], result: dict) -> str:
    stats_rows = "".join(
        f"<tr><td>{html.escape(c)}</td><td>{d['mean']}</td><td>{d['median']}</td>"
        f"<td>{d['std']}</td><td>{d['min']}</td><td>{d['max']}</td></tr>"
        for c, d in result["descriptive_statistics"].items())
    corr_rows = "".join(f"<tr><td>{html.escape(c)}</td><td>{v}</td></tr>"
                        for c, v in result["correlations_with_final_score"].items())
    m = result["multiple_regression"]
    coef_rows = "".join(f"<tr><td>{html.escape(f)}</td><td>{c}</td></tr>"
                        for f, c in zip(m["features"], m["coefficients"]))
    groups = result["group_comparison_extracurricular"]
    group_text = "; ".join(f"{html.escape(g)}: mean {d['mean']} (n={d['count']})"
                           for g, d in groups.items())
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Student Performance Analytics</title><style>{CSS}</style></head><body><main>
<h1>Student Performance Analytics</h1>
<p class="sub">{result['dataset']['students']} fictional students (deterministic sample, seed 42). Pure-Python statistics and regression — no external libraries.</p>
<section><h2>Descriptive statistics</h2><div class="wrap"><table>
<thead><tr><th>Variable</th><th>Mean</th><th>Median</th><th>Std dev</th><th>Min</th><th>Max</th></tr></thead>
<tbody>{stats_rows}</tbody></table></div>
<p>Final score by extracurricular participation — {group_text}.</p></section>
<section><h2>Study hours vs final score</h2>{_scatter_svg(rows)}
<p>Red line: simple linear regression (slope {result['simple_regression_study_hours']['slope']},
intercept {result['simple_regression_study_hours']['intercept']}).</p></section>
<section><h2>Final score distribution</h2>{_bar_svg(result['final_score_distribution'])}</section>
<section><h2>Correlations with final score (Pearson)</h2><div class="wrap"><table>
<thead><tr><th>Variable</th><th>r</th></tr></thead><tbody>{corr_rows}</tbody></table></div></section>
<section><h2>Multiple linear regression</h2><div class="wrap"><table>
<thead><tr><th>Feature</th><th>Coefficient</th></tr></thead><tbody>{coef_rows}</tbody></table></div>
<p>Intercept: {m['intercept']}<br>
All-data fit: MAE {m['train_metrics_all_data']['mae']}, RMSE {m['train_metrics_all_data']['rmse']}, R² {m['train_metrics_all_data']['r2']}<br>
Held-out test (80/20 split): MAE {m['test_metrics_80_20_split']['mae']}, RMSE {m['test_metrics_80_20_split']['rmse']}, R² {m['test_metrics_80_20_split']['r2']}</p>
<p class="sub">Correlation/regression on fictional data demonstrates method only — it does not prove real-world causation.</p></section>
</main></body></html>"""
