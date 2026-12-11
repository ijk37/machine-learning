#!/usr/bin/env python3
"""
make_data.py: generate the two datasets for the evaluation lab (seed 37).

  scores.csv    1,000 test cases from a screening problem (about 1 in 8 is
                positive), each scored by two models:
                  model A outputs calibrated probabilities from a smooth signal
                  model B is sure about half of the positives and confused
                  about the rest, so its ROC curve crosses A's
  patients.csv  240 invented patients with two numeric measurements and a
                diagnosis: small enough that a single holdout split is noisy

Run:  python make_data.py
"""
import csv
import math
import random

SEED = 37


def sigmoid(t):
    return 1 / (1 + math.exp(-t))


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, 1001):
        x = rng.gauss(0, 1)
        p = sigmoid(-2.6 + 1.6 * x)
        y = 1 if rng.random() < p else 0
        if y == 1:
            b = sigmoid(rng.gauss(2.5, 0.8)) if rng.random() < 0.55 else sigmoid(rng.gauss(-0.8, 1.0))
        else:
            b = sigmoid(rng.gauss(-1.3, 0.9))
        rows.append({"case": f"T{i:04d}", "actual": y, "score_a": round(p, 4), "score_b": round(b, 4)})
    with open("scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    pos = sum(r["actual"] for r in rows)

    patients = []
    for i in range(1, 241):
        sick = rng.random() < 0.4
        glucose = rng.gauss(128 if sick else 102, 18)
        bmi = rng.gauss(31 if sick else 27, 4.5)
        patients.append({"patient": f"H{i:03d}", "glucose": round(glucose), "bmi": round(bmi, 1),
                         "diagnosis": "positive" if sick else "negative"})
    with open("patients.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(patients[0].keys()))
        w.writeheader()
        w.writerows(patients)
    sick = sum(p["diagnosis"] == "positive" for p in patients)
    print(f"wrote scores.csv: 1000 cases, {pos} positive; patients.csv: 240 patients, {sick} positive")


if __name__ == "__main__":
    main()
