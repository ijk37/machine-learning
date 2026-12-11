#!/usr/bin/env python3
"""
evaluate.py: an evaluation lab for classifiers.

Standard library only.

  python evaluate.py metrics --threshold 0.5   confusion matrices and every metric, for models A and B
  python evaluate.py roc                       ROC points, AUC two ways, an ASCII plot and output/roc.svg
  python evaluate.py cost --fn-cost 20         the cheapest threshold when misses and false alarms cost differently
  python evaluate.py variance                  how much a holdout estimate wobbles, versus cross-validation
  python evaluate.py dredge                    the multiple comparisons trap, measured
  python evaluate.py demo                      all of the above
  python evaluate.py selftest                  check the code against the Module 08 exercises
"""
import argparse
import csv
import math
import os
import random
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37


def load_scores(path="scores.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = [int(r["actual"]) for r in rows]
    return y, {"A": [float(r["score_a"]) for r in rows], "B": [float(r["score_b"]) for r in rows]}


# ── Confusion-matrix metrics ────────────────────────────────────────────────
def confusion(y, scores, t):
    tp = sum(1 for a, s in zip(y, scores) if s >= t and a == 1)
    fp = sum(1 for a, s in zip(y, scores) if s >= t and a == 0)
    fn = sum(1 for a, s in zip(y, scores) if s < t and a == 1)
    tn = len(y) - tp - fp - fn
    return tp, fp, fn, tn


def rates(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": (tp + tn) / n, "error": (fp + fn) / n, "precision": prec, "recall": rec,
            "specificity": spec, "FPR": 1 - spec, "F1": f1}


def section_metrics(y, models, t=0.5):
    pos = sum(y)
    print(f"{len(y)} test cases, {pos} positive ({pos / len(y):.1%}); predict positive when score ≥ {t}")
    print(f"   always predicting negative would score {1 - pos / len(y):.1%} accuracy")
    for name, s in models.items():
        tp, fp, fn, tn = confusion(y, s, t)
        m = rates(tp, fp, fn, tn)
        print(f"\nmodel {name}:            predicted +   predicted −")
        print(f"   actual +    {tp:>14}   {fn:>11}")
        print(f"   actual −    {fp:>14}   {tn:>11}")
        print("   " + "   ".join(f"{k} {v:.3f}" for k, v in m.items()))


# ── ROC and AUC ─────────────────────────────────────────────────────────────
def roc_points(y, scores):
    """(FPR, TPR) as the threshold is lowered past each distinct score."""
    pos, neg = sum(y), len(y) - sum(y)
    pairs = sorted(zip(scores, y), key=lambda t: -t[0])
    pts, tp, fp, i = [(0.0, 0.0)], 0, 0, 0
    while i < len(pairs):
        s = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == s:          # ties move together
            tp += pairs[i][1]
            fp += 1 - pairs[i][1]
            i += 1
        pts.append((fp / neg, tp / pos))
    return pts


def auc_trapezoid(pts):
    return sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(pts, pts[1:]))


def auc_rank(y, scores):
    """Probability that a random positive outscores a random negative (ties count half)."""
    pos = [s for s, a in zip(scores, y) if a == 1]
    neg = sorted(s for s, a in zip(scores, y) if a == 0)
    import bisect
    wins = 0.0
    for p in pos:
        lo, hi = bisect.bisect_left(neg, p), bisect.bisect_right(neg, p)
        wins += lo + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))


def tpr_at(pts, fpr):
    return max(t for f, t in pts if f <= fpr + 1e-12)


def ascii_roc(curves, size=20):
    grid = [[" "] * (2 * size + 1) for _ in range(size + 1)]
    for i in range(size + 1):
        grid[size - i][2 * i] = "·"                         # the diagonal: random guessing
    for mark, pts in curves.items():
        for col in range(2 * size + 1):
            fpr = col / (2 * size)
            row = size - round(tpr_at(pts, fpr) * size)
            grid[row][col] = mark if grid[row][col] in " ·" else "*"
    lines = []
    for r, row in enumerate(grid):
        label = f"{1 - r / size:.1f} │" if r % 5 == 0 else "    │"
        lines.append(label + "".join(row))
    lines.append("    └" + "─" * (2 * size + 1))
    lines.append("     0" + " " * (2 * size - 7) + "FPR 1.0")
    return lines


def write_svg(curves, path, colors={"A": "#9B1B5F", "B": "#3B4BA8"}):
    w = h = 360
    pad = 40
    sx = lambda f: pad + f * (w - 2 * pad)
    sy = lambda t: h - pad - t * (h - 2 * pad)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" font-size="12">',
             f'<rect width="{w}" height="{h}" fill="white"/>',
             f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" stroke="#999" stroke-dasharray="4 4"/>',
             f'<rect x="{pad}" y="{pad}" width="{w - 2 * pad}" height="{h - 2 * pad}" fill="none" stroke="#333"/>',
             f'<text x="{w / 2}" y="{h - 8}" text-anchor="middle">false positive rate</text>',
             f'<text x="12" y="{h / 2}" text-anchor="middle" transform="rotate(-90 12 {h / 2})">true positive rate</text>']
    for k, (name, (pts, auc)) in enumerate(curves.items()):
        d = " ".join(f"{sx(f):.1f},{sy(t):.1f}" for f, t in pts)
        parts.append(f'<polyline points="{d}" fill="none" stroke="{colors[name]}" stroke-width="2"/>')
        parts.append(f'<text x="{w - pad - 8}" y="{h - pad - 12 - 16 * k}" text-anchor="end" '
                     f'fill="{colors[name]}">model {name} (AUC {auc:.3f})</text>')
    parts.append("</svg>")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def section_roc(y, models):
    curves, svg = {}, {}
    for name, s in models.items():
        pts = roc_points(y, s)
        a1, a2 = auc_trapezoid(pts), auc_rank(y, s)
        curves[name] = pts
        svg[name] = (pts, a1)
        print(f"model {name}: AUC {a1:.3f} (area under the curve) = {a2:.3f} (share of positive–negative "
              f"pairs ranked correctly)")
    print("   true positive rate at a fixed false positive rate:")
    print("   FPR      " + "   ".join(f"{f:>5.0%}" for f in (0.01, 0.05, 0.10, 0.20, 0.40)))
    for name, pts in curves.items():
        print(f"   model {name}  " + "   ".join(f"{tpr_at(pts, f):>5.1%}" for f in (0.01, 0.05, 0.10, 0.20, 0.40)))
    print("\nROC curves (A, B; * where they meet; · is the diagonal):")
    for line in ascii_roc(curves):
        print("   " + line)
    path = os.path.join("output", "roc.svg")
    write_svg(svg, path)
    print(f"   wrote {path}")


# ── Cost-sensitive thresholds ───────────────────────────────────────────────
def section_cost(y, models, fn_cost=20.0, fp_cost=1.0):
    theory = fp_cost / (fp_cost + fn_cost)
    print(f"a missed positive costs {fn_cost:g}, a false alarm costs {fp_cost:g}")
    print(f"   for calibrated probabilities the cheapest threshold is C(FP) / (C(FP) + C(FN)) = {theory:.3f}")
    grid = [i / 1000 for i in range(1, 1000)]
    for name, s in models.items():
        costs = []
        for t in grid:
            tp, fp, fn, tn = confusion(y, s, t)
            costs.append((fn * fn_cost + fp * fp_cost, t, fp, fn))
        best = min(costs)
        at_half = next(c for c in costs if abs(c[1] - 0.5) < 1e-9)
        at_theory = min(costs, key=lambda c: abs(c[1] - theory))
        print(f"   model {name}: cost at 0.5 = {at_half[0]:,.0f} ({at_half[2]} FP, {at_half[3]} FN);  "
              f"at {theory:.3f} = {at_theory[0]:,.0f};  best = {best[0]:,.0f} at threshold {best[1]:.3f} "
              f"({best[2]} FP, {best[3]} FN)")
    print("   the formula works for model A (its scores are calibrated probabilities) but not for B")


# ── Holdout versus cross-validation ────────────────────────────────────────
def load_patients(path="patients.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [((float(r["glucose"]), float(r["bmi"])), r["diagnosis"]) for r in rows]


def nearest_centroid(train):
    """A tiny classifier: standardize, then predict the class whose mean is closest."""
    cols = list(zip(*(x for x, _ in train)))
    mu = [statistics.mean(c) for c in cols]
    sd = [statistics.pstdev(c) for c in cols]
    z = lambda x: [(a - m) / s for a, m, s in zip(x, mu, sd)]
    cents = {}
    for label in {lab for _, lab in train}:
        pts = [z(x) for x, lab in train if lab == label]
        cents[label] = [statistics.mean(c) for c in zip(*pts)]
    def predict(x):
        zx = z(x)
        return min(cents, key=lambda c: sum((a - b) ** 2 for a, b in zip(zx, cents[c])))
    return predict


def acc_of(predict, rows):
    return sum(1 for x, lab in rows if predict(x) == lab) / len(rows)


def cv_estimate(rows, k, rng):
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    fold = [idx[i::k] for i in range(k)]
    correct = 0
    for f in fold:
        held = set(f)
        model = nearest_centroid([rows[i] for i in idx if i not in held])
        correct += sum(1 for i in f if model(rows[i][0]) == rows[i][1])
    return correct / len(rows)


def section_variance(reps=200):
    rows = load_patients()
    rng = random.Random(SEED)
    hold = []
    for _ in range(reps):
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        cut = len(rows) * 2 // 3
        model = nearest_centroid([rows[i] for i in idx[:cut]])
        hold.append(acc_of(model, [rows[i] for i in idx[cut:]]))
    cv = [cv_estimate(rows, 10, rng) for _ in range(reps // 10)]
    loo = cv_estimate(rows, len(rows), rng)
    print(f"{len(rows)} patients, nearest-centroid classifier on glucose and BMI")
    print(f"   {'method':<36} {'runs':>4}   mean    sd     min    max")
    for name, est in ((f"holdout (2/3 train, 1/3 test)", hold), ("10-fold cross-validation", cv)):
        print(f"   {name:<36} {len(est):>4}  {statistics.mean(est):5.1%}  {statistics.pstdev(est):5.1%}  "
              f"{min(est):5.1%}  {max(est):5.1%}")
    print(f"   {'leave-one-out (deterministic)':<36} {1:>4}  {loo:5.1%}")
    lucky = sum(1 for h in hold if h >= statistics.mean(hold) + 0.05)
    print(f"   {lucky} of {reps} holdout splits overstate accuracy by 5 points or more")


# ── Multiple comparisons ────────────────────────────────────────────────────
def binom_tail(n, k):
    """P(X ≥ k) for X ~ Binomial(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def section_dredge(n=60, features=50):
    rng = random.Random(SEED)
    label = [rng.randint(0, 1) for _ in range(n)]
    cols = [[rng.randint(0, 1) for _ in range(n)] for _ in range(features)]
    best = (0, None, None)
    for j, col in enumerate(cols):
        agree = sum(1 for a, b in zip(col, label) if a == b) / n
        acc, flip = (agree, False) if agree >= 0.5 else (1 - agree, True)
        if acc > best[0]:
            best = (acc, j, flip)
    acc, j, flip = best
    fresh = 20000
    hits = sum(1 for _ in range(fresh) if rng.randint(0, 1) == rng.randint(0, 1))
    print(f"{features} features of pure noise (coin flips) and a label that is also a coin flip, n = {n}")
    print(f"   best feature on this data: noise_{j + 1:02d}, accuracy {acc:.1%}"
          f"{' (with its values flipped)' if flip else ''}")
    print(f"   the same rule on {fresh:,} fresh records: {hits / fresh:.1%}")
    k = math.ceil(acc * n)
    p_one = 2 * binom_tail(n, k)
    print(f"   chance that one noise feature reaches {k}/{n} or better (either polarity): {p_one:.3f}")
    print(f"   chance that at least one of {features} does: {1 - (1 - p_one) ** features:.2f}")
    print(f"   a Bonferroni-style correction would demand p < {0.05 / features:.4f} for each feature")


def selftest():
    m = rates(60, 40, 20, 880)
    print("TP 60, FP 40, FN 20, TN 880: " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()))
    assert (round(m["accuracy"], 2), round(m["precision"], 2), round(m["recall"], 2),
            round(m["specificity"], 3), round(m["F1"], 3)) == (0.94, 0.6, 0.75, 0.957, 0.667)
    s = [0.95, 0.90, 0.80, 0.75, 0.60, 0.55, 0.45, 0.40, 0.30, 0.10]
    y = [1, 1, 0, 1, 1, 0, 0, 1, 0, 0]
    pts = roc_points(y, s)
    print(f"exercise Q5 ROC points: {[(round(f, 1), round(t, 1)) for f, t in pts]}")
    print(f"AUC {auc_trapezoid(pts):.2f} (trapezoid) = {auc_rank(y, s):.2f} (pairs); "
          f"at 0.5: TP, FP, FN, TN = {confusion(y, s, 0.5)}")
    assert round(auc_trapezoid(pts), 2) == 0.80 == round(auc_rank(y, s), 2)
    assert confusion(y, s, 0.5) == (4, 2, 1, 3)
    print(f"multiple comparisons: 1 − 0.95^50 = {1 - 0.95 ** 50:.2f}")
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Evaluation lab (standard library only).")
    ap.add_argument("command", choices=["metrics", "roc", "cost", "variance", "dredge", "demo", "selftest"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--fn-cost", type=float, default=20.0)
    ap.add_argument("--fp-cost", type=float, default=1.0)
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return
    y, models = load_scores()
    if a.command == "metrics":
        section_metrics(y, models, a.threshold)
    elif a.command == "roc":
        section_roc(y, models)
    elif a.command == "cost":
        section_cost(y, models, a.fn_cost, a.fp_cost)
    elif a.command == "variance":
        section_variance()
    elif a.command == "dredge":
        section_dredge()
    else:
        for i, (title, fn) in enumerate((
                ("Metrics at threshold 0.5", lambda: section_metrics(y, models, 0.5)),
                ("ROC and AUC", lambda: section_roc(y, models)),
                ("Costs and thresholds", lambda: section_cost(y, models, 20.0, 1.0)),
                ("Holdout versus cross-validation", section_variance),
                ("Multiple comparisons", section_dredge))):
            print(("\n" if i else "") + f"== {title} ==")
            fn()


if __name__ == "__main__":
    main()
