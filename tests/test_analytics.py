import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.cli import main
from analytics.dataset import generate_students, load_students, write_csv
from analytics.regression import (metrics, multiple_linear_regression, predict,
                                  simple_linear_regression)
from analytics.report import analyze, render_html
from analytics.stats import describe, group_means, histogram, mean, median, pearson, std

ROOT = Path(__file__).resolve().parents[1]

class TestStats(unittest.TestCase):
    def test_mean_median_std_known_values(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(median([3, 1, 2]), 2)
        self.assertEqual(median([1, 2, 3, 4]), 2.5)
        self.assertAlmostEqual(std([2, 4, 4, 4, 5, 5, 7, 9]), 2.0)  # classic example
        self.assertEqual(describe([10, 20])["count"], 2)
    def test_empty_input_raises(self):
        with self.assertRaises(ValueError): mean([])
    def test_histogram_and_groups(self):
        dist = histogram([0, 10, 20, 30, 100], bins=5)
        self.assertEqual(sum(d["count"] for d in dist), 5)
        groups = group_means([{"g": "yes", "v": 80}, {"g": "yes", "v": 90},
                              {"g": "no", "v": 60}], "g", "v")
        self.assertEqual(groups["yes"], {"count": 2, "mean": 85.0})

class TestCorrelation(unittest.TestCase):
    def test_perfect_positive_and_negative(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(pearson([1, 2, 3], [6, 4, 2]), -1.0)
    def test_known_value_and_constant(self):
        self.assertAlmostEqual(pearson([1, 2, 3, 4], [1, 3, 2, 4]), 0.8)
        self.assertEqual(pearson([5, 5, 5], [1, 2, 3]), 0.0)
    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError): pearson([1, 2], [1])

class TestRegression(unittest.TestCase):
    def test_simple_recovers_line(self):
        reg = simple_linear_regression([0, 1, 2, 3], [5, 7, 9, 11])  # y=2x+5
        self.assertAlmostEqual(reg["slope"], 2.0)
        self.assertAlmostEqual(reg["intercept"], 5.0)
    def test_multiple_recovers_known_coefficients(self):
        # y = 3 + 2*x1 - 1*x2 exactly
        feats = [[x1, x2] for x1 in range(6) for x2 in range(4)]
        y = [3 + 2 * a - b for a, b in feats]
        model = multiple_linear_regression(feats, y)
        self.assertAlmostEqual(model["intercept"], 3.0, places=6)
        self.assertAlmostEqual(model["coefficients"][0], 2.0, places=6)
        self.assertAlmostEqual(model["coefficients"][1], -1.0, places=6)
        self.assertAlmostEqual(predict(model, [[10, 5]])[0], 18.0, places=6)
    def test_singular_features_raise(self):
        with self.assertRaises(ValueError):
            multiple_linear_regression([[1, 1], [2, 2], [3, 3], [4, 4]], [1, 2, 3, 4])
    def test_metrics_known_values(self):
        self.assertEqual(metrics([10, 20], [10, 20]), {"mae": 0.0, "rmse": 0.0, "r2": 1.0})
        m = metrics([10, 20], [12, 18])
        self.assertEqual(m["mae"], 2.0); self.assertEqual(m["rmse"], 2.0)
        self.assertAlmostEqual(m["r2"], 0.84)

class TestDatasetAndPipeline(unittest.TestCase):
    def test_generation_is_deterministic(self):
        self.assertEqual(generate_students(20, 42), generate_students(20, 42))
        self.assertNotEqual(generate_students(20, 42), generate_students(20, 7))
    def test_load_sample_dataset(self):
        rows = load_students(ROOT / "data/students.csv")
        self.assertEqual(len(rows), 120)
        self.assertTrue(all(0 <= r["final_score"] <= 100 for r in rows))
    def test_load_rejects_bad_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"; bad.write_text("a,b\n1,2\n")
            with self.assertRaises(ValueError): load_students(bad)
    def test_analysis_and_report(self):
        rows = generate_students(120, 42)
        result = analyze(rows)
        # Study hours were built in with a strong positive effect.
        self.assertGreater(result["correlations_with_final_score"]["study_hours_per_day"], 0.4)
        self.assertGreater(result["multiple_regression"]["test_metrics_80_20_split"]["r2"], 0.5)
        html = render_html(rows, result)
        for fragment in ["<svg", "Student Performance Analytics", "Multiple linear regression"]:
            self.assertIn(fragment, html)
    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "students.csv"; out = Path(tmp) / "out"
            write_csv(generate_students(60, 42), data)
            self.assertEqual(main(["analyze", "--input", str(data), "--outdir", str(out)]), 0)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["dataset"]["students"], 60)
            self.assertTrue((out / "report.html").exists())
            self.assertTrue((out / "correlations.csv").exists())

if __name__ == "__main__":
    unittest.main()
