"""CLI: python -m analytics.cli {generate,analyze} [options]"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
from .dataset import generate_students, load_students, write_csv
from .report import analyze, render_html

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="student-analytics",
                                description="EDA + regression on student performance data.")
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="Regenerate the fictional sample dataset")
    g.add_argument("--output", default="data/students.csv")
    g.add_argument("--students", type=int, default=120)
    g.add_argument("--seed", type=int, default=42)
    a = sub.add_parser("analyze", help="Run EDA + regression and write outputs")
    a.add_argument("--input", default="data/students.csv")
    a.add_argument("--outdir", default="output")
    return p

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate":
            rows = generate_students(args.students, args.seed)
            write_csv(rows, args.output)
            print(f"Wrote {len(rows)} fictional students (seed {args.seed}) to {args.output}")
            return 0
        rows = load_students(args.input)
        result = analyze(rows)
        out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (out / "report.html").write_text(render_html(rows, result), encoding="utf-8")
        with open(out / "correlations.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh); writer.writerow(["variable", "pearson_r_with_final_score"])
            writer.writerows(result["correlations_with_final_score"].items())
        m = result["multiple_regression"]["test_metrics_80_20_split"]
        print(f"Analyzed {len(rows)} students -> {out}/summary.json, {out}/report.html, {out}/correlations.csv")
        print(f"Held-out test metrics: MAE={m['mae']} RMSE={m['rmse']} R2={m['r2']}")
        print(f"Correlations: {result['correlations_with_final_score']}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr); return 2

if __name__ == "__main__":
    raise SystemExit(main())
