#!/usr/bin/env python3
"""
make_data.py: generate the two datasets for the neural network project (seed 37).

  spiral.csv  3 interleaved spiral arms, 80 points each, every arm winding
              about one full turn: no straight line (or pair of lines)
              separates them, so a hidden layer is needed
  rings.csv   two noisy concentric rings with 12% of labels flipped. The first
              100 rows are for training, the next 100 for validation, and the
              last 400 for testing: a small, noisy training set that a big
              network can memorize

Run:  python make_data.py
"""
import csv
import math
import random

SEED = 37


def main():
    rng = random.Random(SEED)
    pts = []
    for c in range(3):
        for i in range(80):
            r = 0.1 + 0.9 * i / 79
            t = c * 2 * math.pi / 3 + 6.5 * r + rng.gauss(0, 0.18)
            pts.append({"x1": round(r * math.sin(t), 4), "x2": round(r * math.cos(t), 4), "arm": c})
    rng.shuffle(pts)
    with open("spiral.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["x1", "x2", "arm"])
        w.writeheader()
        w.writerows(pts)

    rings = []
    for _ in range(600):
        inner = rng.random() < 0.5
        r = rng.gauss(1.0 if inner else 2.0, 0.3)
        a = rng.uniform(0, 2 * math.pi)
        label = 0 if inner else 1
        if rng.random() < 0.12:
            label = 1 - label
        rings.append({"x1": round(r * math.cos(a), 4), "x2": round(r * math.sin(a), 4), "outer": label})
    with open("rings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["x1", "x2", "outer"])
        w.writeheader()
        w.writerows(rings)
    print("wrote spiral.csv (240 points, 3 arms) and rings.csv (600 points: 100 train, 100 validation, 400 test)")


if __name__ == "__main__":
    main()
