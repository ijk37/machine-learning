#!/usr/bin/env python3
"""
knn.py: k-nearest neighbors, and how to choose k honestly.

Standard library only.

  python knn.py choose        pick k by 10-fold cross-validation, then test once
  python knn.py map           ASCII decision maps for a small, a chosen and a large k
  python knn.py scaling       raw versus min-max versus z-score features
  python knn.py irrelevant    what useless attributes do to k-NN
  python knn.py weighted      majority voting versus 1/d² weighting
  python knn.py kdtree        how many distances a k-d tree saves
  python knn.py demo          all of the above
  python knn.py selftest      check the vote counting against the Module 07 exercise
"""
import argparse
import csv
import heapq
import math
import random
import statistics
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37
FEATURES = ["temperature_c", "vibration_mm_s"]
TARGET = "status"


# ── Data ────────────────────────────────────────────────────────────────────
def load(path="machines.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in ("temperature_c", "vibration_mm_s", "humidity_pct"):
            r[c] = float(r[c])
    return rows


def split(rows, test_fraction=0.3, seed=SEED):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = round(len(rows) * (1 - test_fraction))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


class Scaler:
    """Fit on training rows only; 'raw', 'minmax' or 'z'."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, rows, cols):
        self.cols = cols
        self.stats = []
        for c in cols:
            xs = [r[c] for r in rows]
            if self.kind == "minmax":
                self.stats.append((min(xs), max(xs) - min(xs)))
            elif self.kind == "z":
                self.stats.append((statistics.mean(xs), statistics.pstdev(xs)))
            else:
                self.stats.append((0.0, 1.0))
        return self

    def vector(self, r):
        return tuple((r[c] - a) / b for c, (a, b) in zip(self.cols, self.stats))


# ── k-NN ────────────────────────────────────────────────────────────────────
def distance(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))


def vote(neighbors, weighted=False):
    """neighbors: list of (distance, label), nearest first."""
    scores = Counter()
    for d, label in neighbors:
        scores[label] += 1 / (d * d) if weighted and d > 0 else (1e9 if weighted else 1)
    top = max(scores.values())
    tied = [label for label, s in scores.items() if s == top]
    if len(tied) == 1:
        return tied[0]
    for _, label in neighbors:              # break ties by the nearest tied neighbor
        if label in tied:
            return label


class KNN:
    def __init__(self, k=5, weighted=False, scaler="z", cols=FEATURES):
        self.k, self.weighted, self.scaler_kind, self.cols = k, weighted, scaler, cols

    def fit(self, rows):
        self.scaler = Scaler(self.scaler_kind).fit(rows, self.cols)
        self.points = [(self.scaler.vector(r), r[TARGET]) for r in rows]
        return self

    def neighbors(self, r, k=None):
        q = self.scaler.vector(r)
        return heapq.nsmallest(k or self.k, ((distance(q, p), lab) for p, lab in self.points),
                               key=lambda t: t[0])

    def predict(self, r):
        return vote(self.neighbors(r), self.weighted)


def accuracy(model, rows):
    return sum(1 for r in rows if model.predict(r) == r[TARGET]) / len(rows)


def folds(rows, k=10, seed=SEED):
    """Stratified folds: each class dealt out round-robin after shuffling."""
    rng = random.Random(seed)
    out = [[] for _ in range(k)]
    i = 0
    for label in sorted({r[TARGET] for r in rows}):
        group = [r for r in rows if r[TARGET] == label]
        rng.shuffle(group)
        for r in group:
            out[i % k].append(r)
            i += 1
    return out


def cv_accuracy(rows, make_model, k=10):
    parts = folds(rows, k)
    scores = []
    for i in range(k):
        test = parts[i]
        train = [r for j, p in enumerate(parts) if j != i for r in p]
        scores.append(accuracy(make_model().fit(train), test))
    return statistics.mean(scores), statistics.stdev(scores)


# ── Sections ────────────────────────────────────────────────────────────────
def section_choose(rows):
    train, test = split(rows)
    print(f"choosing k by 10-fold cross-validation on the {len(train)} training machines "
          f"(z-scored temperature and vibration)")
    print("   k    CV accuracy   (± sd)    CV error  #")
    results = []
    for k in [1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 101]:
        mean, sd = cv_accuracy(train, lambda: KNN(k))
        results.append((k, mean))
        bar = "#" * round((1 - mean) * 100)
        print(f"   {k:<4} {mean:>11.1%}   (±{sd:.1%})    {1 - mean:>7.1%}  {bar}")
    best_k = max(results, key=lambda t: (t[1], -t[0]))[0]
    model = KNN(best_k).fit(train)
    print(f"   chosen k = {best_k}; trained on all {len(train)} training machines, it scores "
          f"{accuracy(model, test):.1%} on the {len(test)} test machines (used once, now)")
    one = KNN(1).fit(train)
    print(f"   for comparison, k = 1 scores {accuracy(one, train):.1%} on its own training data "
          f"and {accuracy(one, test):.1%} on the test machines")
    return best_k


def ascii_map(model, train, width=60, height=18):
    t_lo, t_hi, v_lo, v_hi = 20, 95, 0.0, 1.5
    lines = []
    for row in range(height):
        vib = v_hi - (row + 0.5) * (v_hi - v_lo) / height
        chars = []
        for col in range(width):
            temp = t_lo + (col + 0.5) * (t_hi - t_lo) / width
            r = {"temperature_c": temp, "vibration_mm_s": vib, "humidity_pct": 50.0}
            chars.append("#" if model.predict(r) == "fault" else "·")
        label = f"{vib:4.2f} │" if row % 4 == 0 else "     │"
        lines.append(label + "".join(chars))
    lines.append("     └" + "─" * width)
    lines.append(f"      {t_lo} °C" + " " * (width - 14) + f"{t_hi} °C")
    return lines


def section_map(rows, best_k=5):
    train, test = split(rows)
    for k in (1, best_k, 101):
        model = KNN(k).fit(train)
        print(f"\nk = {k}: training accuracy {accuracy(model, train):.1%}, test accuracy "
              f"{accuracy(model, test):.1%}   (# = predicted fault; vibration up, temperature across)")
        for line in ascii_map(model, train):
            print("   " + line)


def section_scaling(rows, k=5):
    train, test = split(rows)
    print(f"scaling (k = {k}; scalers fitted on the training machines only):")
    print(f"   {'features':<24} {'raw':>6}  {'min-max':>8}  {'z-score':>8}")
    accs = [accuracy(KNN(k, scaler=s).fit(train), test) for s in ("raw", "minmax", "z")]
    print(f"   {'temperature + vibration':<24} {accs[0]:>6.1%}  {accs[1]:>8.1%}  {accs[2]:>8.1%}")
    temp_only = accuracy(KNN(k, scaler="raw", cols=["temperature_c"]).fit(train), test)
    print(f"   {'temperature alone':<24} {temp_only:>6.1%}")
    spread = {c: statistics.pstdev([r[c] for r in train]) for c in FEATURES}
    print("   standard deviations: " + ", ".join(f"{c} {s:.2f}" for c, s in spread.items()))
    t, v = spread["temperature_c"] ** 2, spread["vibration_mm_s"] ** 2
    print(f"   between two random machines, temperature supplies {t / (t + v):.2%} of the squared raw "
          f"distance; vibration only matters among machines with almost equal temperatures")


def section_irrelevant(rows, k=5):
    train, test = split(rows)
    rng = random.Random(SEED)
    extra = [f"noise_{i}" for i in range(1, 6)]
    for r in rows:
        for c in extra:
            r[c] = rng.uniform(0, 1)
    print(f"irrelevant attributes (k = {k}, z-scored):")
    sets = [("temperature + vibration", FEATURES),
            ("+ humidity", FEATURES + ["humidity_pct"]),
            ("+ humidity + 2 noise columns", FEATURES + ["humidity_pct"] + extra[:2]),
            ("+ humidity + 5 noise columns", FEATURES + ["humidity_pct"] + extra)]
    for name, cols in sets:
        mean, _ = cv_accuracy(train, lambda: KNN(k, cols=cols))
        acc = accuracy(KNN(k, cols=cols).fit(train), test)
        print(f"   {name:<30} CV {mean:6.1%}   test {acc:6.1%}")


def section_weighted(rows):
    train, test = split(rows)
    print("majority voting versus distance weighting (w = 1/d²), 10-fold CV on the training machines:")
    print("   k     majority   weighted")
    for k in (1, 5, 11, 31, 101):
        m, _ = cv_accuracy(train, lambda: KNN(k))
        w, _ = cv_accuracy(train, lambda: KNN(k, weighted=True))
        print(f"   {k:<4}  {m:>8.1%}   {w:>8.1%}")
    print("   weighting matters most for large k: far neighbors stop outvoting near ones")


# ── k-d tree ────────────────────────────────────────────────────────────────
class KDNode:
    __slots__ = ("point", "label", "axis", "left", "right")

    def __init__(self, point, label, axis, left, right):
        self.point, self.label, self.axis, self.left, self.right = point, label, axis, left, right


def build_kd(items, depth=0):
    if not items:
        return None
    axis = depth % len(items[0][0])
    items = sorted(items, key=lambda it: it[0][axis])
    mid = len(items) // 2
    return KDNode(items[mid][0], items[mid][1], axis,
                  build_kd(items[:mid], depth + 1), build_kd(items[mid + 1:], depth + 1))


def kd_search(root, q, k):
    """k nearest neighbors; returns (neighbors nearest first, distance computations)."""
    heap, count = [], [0]                      # heap of (−distance, label)

    def visit(node):
        if node is None:
            return
        d = distance(q, node.point)
        count[0] += 1
        if len(heap) < k:
            heapq.heappush(heap, (-d, node.label))
        elif d < -heap[0][0]:
            heapq.heapreplace(heap, (-d, node.label))
        diff = q[node.axis] - node.point[node.axis]
        near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
        visit(near)
        if len(heap) < k or abs(diff) < -heap[0][0]:   # could the far side hold a closer point?
            visit(far)

    visit(root)
    return sorted(((-d, lab) for d, lab in heap)), count[0]


def section_kdtree(rows, k=5):
    train, test = split(rows)
    model = KNN(k).fit(train)
    root = build_kd(model.points)
    total, agree = 0, 0
    for r in test:
        found, n = kd_search(root, model.scaler.vector(r), k)
        total += n
        agree += vote(found) == model.predict(r)
    print(f"k-d tree over {len(train)} training points (2 dimensions), k = {k}:")
    print(f"   brute force: {len(train)} distances per query")
    print(f"   k-d tree:    {total / len(test):.0f} distances per query on average "
          f"({total / len(test) / len(train):.0%} of brute force)")
    print(f"   same prediction as brute force on {agree} of {len(test)} test machines")


def selftest():
    pts = {"A": ((4, 6), "-"), "B": ((6, 3), "+"), "C": ((8, 5), "+"), "D": ((2, 4), "-"),
           "E": ((5, 9), "-"), "F": ((9, 7), "+"), "G": ((1, 1), "-")}
    q = (5, 5)
    ranked = sorted((distance(q, p), lab, name) for name, (p, lab) in pts.items())
    print("distances: " + ", ".join(f"{n} {d:.2f}" for d, _, n in ranked))
    nb = [(d, lab) for d, lab, _ in ranked]
    votes = [vote(nb[:k]) for k in (1, 3, 5)]
    print(f"majority votes for k = 1, 3, 5: {votes}")
    assert votes == ["-", "+", "-"]
    w3 = Counter()
    for d, lab in nb[:3]:
        w3[lab] += 1 / d ** 2
    print(f"weighted k = 3: − {w3['-']:.3f} versus + {w3['+']:.3f} → {vote(nb[:3], True)}")
    assert vote(nb[:3], True) == "-" and round(w3["-"], 3) == 0.5 and round(w3["+"], 3) == 0.311
    root = build_kd([(p, lab) for p, lab in pts.values()])
    found, _ = kd_search(root, q, 3)
    assert [round(d, 2) for d, _ in found] == [1.41, 2.24, 3.0]
    print("k-d tree finds the same 3 nearest points; selftest passed")


def main():
    ap = argparse.ArgumentParser(description="k-NN and choosing k (standard library only).")
    ap.add_argument("command", choices=["choose", "map", "scaling", "irrelevant", "weighted",
                                        "kdtree", "demo", "selftest"])
    ap.add_argument("--k", type=int, default=5, help="k for map, scaling, irrelevant, kdtree "
                    "(5 is the value cross-validation chooses)")
    ap.add_argument("--file", default="machines.csv")
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return
    rows = load(a.file)
    if a.command == "choose":
        section_choose(rows)
    elif a.command == "map":
        section_map(rows, a.k)
    elif a.command == "scaling":
        section_scaling(rows, a.k)
    elif a.command == "irrelevant":
        section_irrelevant(rows, a.k)
    elif a.command == "weighted":
        section_weighted(rows)
    elif a.command == "kdtree":
        section_kdtree(rows, a.k)
    else:
        print("== Choosing k ==")
        k = section_choose(rows)
        print("\n== Decision maps ==", end="")
        section_map(rows, k)
        print("\n== Scaling ==")
        section_scaling(rows, k)
        print("\n== Irrelevant attributes ==")
        section_irrelevant(rows, k)
        print("\n== Weighted voting ==")
        section_weighted(rows)
        print("\n== k-d tree ==")
        section_kdtree(rows, k)


if __name__ == "__main__":
    main()
