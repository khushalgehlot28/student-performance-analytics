"""Deterministic fictional dataset generation + CSV loading/validation."""
from __future__ import annotations
import csv, random
from pathlib import Path

FIELDS = ["student_id", "study_hours_per_day", "attendance_percent",
          "previous_score", "sleep_hours", "extracurricular", "final_score"]
NUMERIC = FIELDS[1:5] + ["final_score"]

def generate_students(n: int = 120, seed: int = 42) -> list[dict]:
    """Fictional students. final_score is built from known effects + noise,
    so regression should recover roughly: study +4.5/h, attendance +0.25/%,
    previous +0.35/pt, sleep +1.2/h, extracurricular +2."""
    if n < 1: raise ValueError("n must be >= 1")
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        study = round(min(10, max(0.5, rng.gauss(4.5, 1.8))), 1)
        attendance = round(min(100, max(45, rng.gauss(82, 11))), 1)
        previous = round(min(100, max(25, rng.gauss(68, 14))), 1)
        sleep = round(min(10, max(4.5, rng.gauss(7.2, 1.0))), 1)
        extra = "yes" if rng.random() < 0.45 else "no"
        score = (-18 + 4.5 * study + 0.25 * attendance + 0.35 * previous
                 + 1.2 * sleep + (2 if extra == "yes" else 0) + rng.gauss(0, 4))
        rows.append({
            "student_id": f"S{i:03d}", "study_hours_per_day": study,
            "attendance_percent": attendance, "previous_score": previous,
            "sleep_hours": sleep, "extracurricular": extra,
            "final_score": round(min(100, max(0, score)), 1)})
    return rows

def write_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)

def load_students(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [f for f in FIELDS if f not in (reader.fieldnames or [])]
        if missing: raise ValueError(f"CSV missing columns: {missing}")
        rows = []
        for line, row in enumerate(reader, start=2):
            try:
                parsed = {f: float(row[f]) for f in NUMERIC}
            except (TypeError, ValueError):
                raise ValueError(f"Non-numeric value on CSV line {line}") from None
            extra = str(row["extracurricular"]).strip().lower()
            if extra not in ("yes", "no"):
                raise ValueError(f"extracurricular must be yes/no on CSV line {line}")
            if not 0 <= parsed["final_score"] <= 100:
                raise ValueError(f"final_score out of 0-100 on CSV line {line}")
            rows.append({"student_id": str(row["student_id"]).strip(),
                         **parsed, "extracurricular": extra})
    if not rows: raise ValueError("Dataset is empty")
    return rows
