#!/usr/bin/env python3
"""
make_data.py: generate exam.csv, 400 invented students (seed 37).

Each student has hours of study (0–10) and practice tests taken (0–5).
Two labels are stored:

  passed      drawn from the logistic model of the Module 09 exercises,
              P(pass) = σ(−5 + 0.6 × hours + 1.1 × tests): realistic and noisy,
              so no straight line separates passes from fails perfectly
  separable   1 when −5 + 0.6 × hours + 1.1 × tests > 0: the same boundary
              without the noise, so a straight line separates it exactly

Run:  python make_data.py
"""
import csv
import math
import random

SEED = 37


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, 401):
        hours = round(rng.uniform(0, 10), 1)
        tests = rng.randint(0, 5)
        t = -5 + 0.6 * hours + 1.1 * tests
        p = 1 / (1 + math.exp(-t))
        rows.append({"student": f"S{i:03d}", "hours": hours, "tests": tests,
                     "passed": 1 if rng.random() < p else 0, "separable": 1 if t > 0 else 0})
    with open("exam.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote exam.csv: 400 students, {sum(r['passed'] for r in rows)} passed "
          f"({sum(r['separable'] for r in rows)} above the noise-free boundary)")


if __name__ == "__main__":
    main()
