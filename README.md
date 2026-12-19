# Student Performance Analytics

Exploratory data analysis and linear regression on student performance —
implemented **from scratch in pure Python** (no pandas / scikit-learn), so every
formula is visible and testable. Generates a JSON/CSV summary and a
self-contained **HTML report with inline SVG charts** (scatter plot with
regression line + score histogram).

> **Demo note:** The dataset is **fictional**, generated deterministically
> (seed 42) by the included generator — 120 invented students, no real people.
> A ready-to-open report is in [`output/report.html`](output/report.html)
> (regenerate it any time with the commands below). Because the data is
> synthetic with known built-in effects, results demonstrate the method only;
> they do not prove anything about real students.

## Problem statement

Which habits are associated with higher final scores — study hours, attendance,
previous performance, sleep, extracurricular activities? This project answers
that question end-to-end: load a dataset, summarise it (EDA), measure
correlations, fit simple and multiple linear regression models, and evaluate
them honestly on held-out data.

## Key features

- Deterministic fictional dataset generator (seeded; known ground-truth effects)
- EDA from scratch: mean, median, standard deviation, min/max, histogram
  distribution, group comparison (extracurricular yes/no)
- **Pearson correlation** implemented from scratch
- **Simple linear regression** (closed form) and **multiple linear regression**
  (normal equation solved by Gaussian elimination with partial pivoting)
- Model evaluation: **MAE, RMSE, R²**, including an 80/20 held-out test split
- Outputs: `summary.json`, `correlations.csv`, and responsive `report.html`
  with inline SVG scatter + bar charts (no external assets)
- Input validation with clear errors (missing columns, non-numeric values,
  out-of-range scores)

## Tech stack

- Python 3.10+ **standard library only** (`csv`, `json`, `math`, `random`, `argparse`)
- Tests: `unittest` (no installs needed)

## Installation

No installation or dependencies. Clone/copy the folder and run with Python 3.10+:

```bash
cd student-performance-analytics
python3 --version   # 3.10+
```

## Setup / run commands

```bash
# (Optional) regenerate the fictional dataset — same seed, same data
python3 -m analytics.cli generate --output data/students.csv --students 120 --seed 42

# Run the full analysis -> output/summary.json, output/report.html, output/correlations.csv
python3 -m analytics.cli analyze --input data/students.csv --outdir output

# Run the tests
python3 -m unittest discover -s tests -v
```

Then open `output/report.html` in any browser.

## Dataset

`data/students.csv` — 120 fictional students:

| Column | Meaning |
|---|---|
| `student_id` | `S001`…`S120` |
| `study_hours_per_day` | Self-reported study hours |
| `attendance_percent` | Attendance percentage |
| `previous_score` | Previous term score (0–100) |
| `sleep_hours` | Average sleep per night |
| `extracurricular` | `yes` / `no` |
| `final_score` | Target variable (0–100) |

The generator builds `final_score` from known effects
(≈ +4.5 per study hour, +0.25 per attendance %, +0.35 per previous-score point,
+1.2 per sleep hour, +2 for extracurricular, plus noise), so a correct
regression should approximately recover them — a built-in sanity check.

## Folder structure

```
student-performance-analytics/
├── analytics/
│   ├── __init__.py    # public API
│   ├── dataset.py     # seeded data generation + CSV loading/validation
│   ├── stats.py       # mean/median/std, Pearson r, histogram, group means
│   ├── regression.py  # simple + multiple regression, MAE/RMSE/R²
│   ├── report.py      # analysis pipeline + HTML/SVG report
│   └── cli.py         # argparse CLI (generate / analyze)
├── data/students.csv  # fictional sample dataset (seed 42)
├── output/            # generated summary.json, report.html, correlations.csv
├── tests/             # unittest suite
├── README.md  LICENSE  .gitignore  requirements.txt
```

## API / CLI reference

No HTTP API or database; the interface is the CLI plus a small Python API:

```python
from analytics import load_students, analyze
from analytics.stats import pearson
from analytics.regression import multiple_linear_regression, metrics

rows = load_students("data/students.csv")
result = analyze(rows)   # dict: EDA, correlations, regressions, metrics
```

| Command | Purpose |
|---|---|
| `generate [--output CSV] [--students N] [--seed S]` | Regenerate fictional dataset |
| `analyze [--input CSV] [--outdir DIR]` | EDA + regression → JSON/CSV/HTML outputs |

**Database schema:** not applicable — data lives in CSV; results in JSON/CSV/HTML.

## What the sample analysis shows

On the bundled fictional data, study hours have the strongest correlation with
final score, and the multiple-regression model explains most of the variance on
held-out students (exact numbers are printed by the CLI and stored in
`output/summary.json`). Treat this as a methods demo, not a research finding.

## Future improvements

- Feature scaling + gradient-descent regression alongside the normal equation
- Train/test shuffling with a seed, and k-fold cross-validation
- Additional models (decision tree from scratch) and residual plots
- Accept a real (anonymised) CSV export from a school/LMS

## License

MIT — see [LICENSE](LICENSE). Copyright 2026 Khushal Gehlot.
