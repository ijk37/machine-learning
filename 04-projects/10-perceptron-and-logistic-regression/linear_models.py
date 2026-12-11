#!/usr/bin/env python3
"""
linear_models.py: the perceptron and logistic regression, side by side.

Standard library only.

  python linear_models.py separable   the perceptron on data a straight line can split
  python linear_models.py noisy       the perceptron (and its pocket) on realistic, overlapping data
  python linear_models.py xor         the perceptron on XOR: a problem no line can solve
  python linear_models.py logistic    logistic regression by gradient descent on cross-entropy
  python linear_models.py map         P(pass) across hours and practice tests, as an ASCII map
  python linear_models.py demo        all of the above
  python linear_models.py selftest    check the code against the Module 09 exercises
"""
import argparse
import csv
import math
import random
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37
TRUE_W = (-5.0, 0.6, 1.1)           # the model that generated the 'passed' labels


def load(label, path="exam.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [((float(r["hours"]), float(r["tests"])), int(r[label])) for r in rows]


def split(data, test_fraction=0.25, seed=SEED):
    idx = list(range(len(data)))
    random.Random(seed).shuffle(idx)
    cut = round(len(data) * (1 - test_fraction))
    return [data[i] for i in idx[:cut]], [data[i] for i in idx[cut:]]


def score(w, x):
    return w[0] + sum(wi * xi for wi, xi in zip(w[1:], x))


def sigmoid(t):
    if t >= 0:
        return 1 / (1 + math.exp(-t))
    e = math.exp(t)
    return e / (1 + e)


# ── Perceptron ──────────────────────────────────────────────────────────────
def batch_perceptron(class1, class2, w, rho=1.0, max_iter=100):
    """The batch perceptron of the notes: w ← w − ρ Σ δₓ x̃ (boundary points count as wrong)."""
    history = [tuple(w)]
    for _ in range(max_iter):
        total = [0.0] * len(w)
        wrong = 0
        for pts, delta in ((class1, -1), (class2, +1)):
            for p in pts:
                xt = (1.0,) + tuple(p)
                s = sum(a * b for a, b in zip(w, xt))
                if (delta == -1 and s <= 0) or (delta == +1 and s >= 0):
                    wrong += 1
                    total = [t + delta * v for t, v in zip(total, xt)]
        if wrong == 0:
            break
        w = [a - rho * t for a, t in zip(w, total)]
        history.append(tuple(w))
    return w, history


def perceptron(data, epochs=100, lr=1.0, seed=SEED, pocket=False, history=None):
    """Online perceptron rule: w ← w + λ (y − ŷ) x̃, labels 0/1. Returns weights and errors per epoch."""
    rng = random.Random(seed)
    w = [0.0, 0.0, 0.0]
    best_w, best_err = list(w), len(data) + 1
    errors = []
    order = list(range(len(data)))
    for _ in range(epochs):
        rng.shuffle(order)
        for i in order:
            x, y = data[i]
            yhat = 1 if score(w, x) > 0 else 0
            if yhat != y:
                w = [w[0] + lr * (y - yhat)] + [wi + lr * (y - yhat) * xi for wi, xi in zip(w[1:], x)]
        err = sum(1 for x, y in data if (score(w, x) > 0) != (y == 1))
        errors.append(err)
        if history is not None:
            history.append(list(w))
        if err < best_err:
            best_w, best_err = list(w), err
        if err == 0:
            break
    return (best_w if pocket else w), errors


def accuracy(w, data):
    return sum(1 for x, y in data if (score(w, x) > 0) == (y == 1)) / len(data)


def boundary_hours(w, tests=2):
    """Hours of study that put a student with this many tests on the boundary."""
    return -(w[0] + w[2] * tests) / w[1]


# ── Logistic regression ─────────────────────────────────────────────────────
def cross_entropy(w, data):
    total = 0.0
    for x, y in data:
        p = min(max(sigmoid(score(w, x)), 1e-12), 1 - 1e-12)
        total -= math.log(p) if y == 1 else math.log(1 - p)
    return total / len(data)


def logistic_gd(data, lr=0.5, epochs=3000):
    """Gradient descent on cross-entropy with standardized inputs; weights returned in raw units."""
    cols = list(zip(*(x for x, _ in data)))
    mu = [statistics.mean(c) for c in cols]
    sd = [statistics.pstdev(c) for c in cols]
    z = [([(v - m) / s for v, m, s in zip(x, mu, sd)], y) for x, y in data]
    w = [0.0] * (len(mu) + 1)
    n = len(z)
    trace = {}
    for epoch in range(1, epochs + 1):
        g = [0.0] * len(w)
        for x, y in z:
            err = sigmoid(score(w, x)) - y          # the gradient of cross-entropy is (p − y) x̃
            g[0] += err
            for j, v in enumerate(x):
                g[j + 1] += err * v
        w = [wi - lr * gi / n for wi, gi in zip(w, g)]
        if epoch in (1, 10, 100, 1000, epochs):
            trace[epoch] = cross_entropy(w, z)
    raw = [w[0] - sum(wj * m / s for wj, m, s in zip(w[1:], mu, sd))] + [wj / s for wj, s in zip(w[1:], sd)]
    return raw, trace


# ── Sections ────────────────────────────────────────────────────────────────
def section_separable():
    train, test = split(load("separable"))
    w, errors = perceptron(train, epochs=1000)
    print(f"perceptron on {len(train)} students whose labels follow −5 + 0.6·hours + 1.1·tests > 0 exactly")
    print(f"   errors per epoch: {', '.join(map(str, errors[:12]))}{' …' if len(errors) > 12 else ''}")
    print(f"   converged after {len(errors)} epochs: no training errors")
    print(f"   weights ({w[0]:.1f}, {w[1]:.1f}, {w[2]:.1f}); with 2 tests the boundary is at "
          f"{boundary_hours(w):.2f} hours (true boundary {boundary_hours(TRUE_W):.2f})")
    print(f"   test accuracy {accuracy(w, test):.1%}: a separating line, but not necessarily the true one")


def section_noisy():
    train, test = split(load("passed"))
    history = []
    w, errors = perceptron(train, epochs=60, history=history)
    wp, _ = perceptron(train, epochs=60, pocket=True)
    print(f"perceptron on {len(train)} students with realistic (noisy) pass/fail labels, 60 epochs")
    print("   training errors per epoch (first 20): " + ", ".join(map(str, errors[:20])))
    print(f"   lowest {min(errors)}, highest {max(errors)}, last {errors[-1]}: it never settles")
    late = [accuracy(h, test) for h in history[-20:]]
    print(f"   test accuracy of the weights after each of the last 20 epochs: "
          f"{min(late):.1%} to {max(late):.1%}, so stopping at an arbitrary epoch is a lottery")
    print(f"   pocket weights (fewest training errors seen, {min(errors)}): test accuracy {accuracy(wp, test):.1%}")


def section_xor():
    data = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
    w, errors = perceptron(data, epochs=40, seed=1)
    print("perceptron on XOR: (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0")
    print(f"   errors per epoch: {', '.join(map(str, errors[:20]))} …")
    print(f"   after 40 epochs it still gets {errors[-1]} of 4 wrong: no single line splits XOR")
    print("   the best any line can do is 3 of 4 (try it: every line leaves one corner on the wrong side)")


def section_logistic():
    train, test = split(load("passed"))
    w, trace = logistic_gd(train)
    print(f"logistic regression, gradient descent on cross-entropy ({len(train)} training students)")
    print("   cross-entropy by epoch: " + ", ".join(f"{e}: {v:.4f}" for e, v in trace.items()))
    print(f"   learned  t = {w[0]:.2f} + {w[1]:.2f}·hours + {w[2]:.2f}·tests")
    print(f"   true     t = {TRUE_W[0]:.2f} + {TRUE_W[1]:.2f}·hours + {TRUE_W[2]:.2f}·tests   (the labels were drawn from this)")
    print(f"   odds ratios: each hour × {math.exp(w[1]):.2f} (true {math.exp(TRUE_W[1]):.2f}); "
          f"each practice test × {math.exp(w[2]):.2f} (true {math.exp(TRUE_W[2]):.2f})")
    print(f"   boundary with 2 tests: {boundary_hours(w):.2f} hours (true {boundary_hours(TRUE_W):.2f})")
    for x in ((4, 1), (6, 2)):
        print(f"   P(pass | {x[0]} h, {x[1]} test{'s' if x[1] > 1 else ''}) = {sigmoid(score(w, x)):.3f} "
              f"(true model {sigmoid(score(TRUE_W, x)):.3f})")
    acc, ce = accuracy(w, test), cross_entropy(w, test)
    print(f"   test: accuracy {acc:.1%}, cross-entropy {ce:.3f}; the true model itself scores "
          f"{accuracy(TRUE_W, test):.1%} and {cross_entropy(TRUE_W, test):.3f}")
    print("   calibration on the test students (predicted P(pass) versus the actual pass rate):")
    bins = [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    for lo, hi in bins:
        grp = [(sigmoid(score(w, x)), y) for x, y in test if lo <= sigmoid(score(w, x)) < hi]
        if grp:
            print(f"   {lo:.1f}–{min(hi, 1):.1f}: {len(grp):>3} students, mean predicted "
                  f"{statistics.mean(p for p, _ in grp):.2f}, actual {statistics.mean(y for _, y in grp):.2f}")
    return w


def section_map():
    train, _ = split(load("passed"))
    w, _ = logistic_gd(train)
    shades = " .:-=+*#%@"
    print("P(pass) from the learned model: ' ' below 0.1 … '@' above 0.9;  | marks the 0.5 boundary")
    for tests in range(5, -1, -1):
        line = ""
        for col in range(51):
            h = col / 5
            p = sigmoid(score(w, (h, tests)))
            line += "|" if abs(p - 0.5) < 0.04 else shades[min(9, int(p * 10))]
        print(f"   {tests} tests │{line}")
    print("           └" + "─" * 51)
    print("            0 h" + " " * 43 + "10 h")


def selftest():
    w, hist = batch_perceptron([(2, 1), (1, 3)], [(0, 0), (-1, 1)], [-1, 1, -1])
    print(f"Q6 batch perceptron: {' → '.join(str(tuple(int(v) for v in h)) for h in hist)}")
    assert [tuple(int(v) for v in h) for h in hist] == [(-1, 1, -1), (1, 4, 3), (-1, 5, 2)]
    d = [score((-6, 3, -4), p) / 5 for p in ((4, 1), (2, 1), (6, 3))]
    print(f"Q5 signed distances: {[round(v, 1) for v in d]}")
    assert [round(v, 1) for v in d] == [0.4, -0.8, 0.0]
    p1, p2 = sigmoid(score(TRUE_W, (4, 1))), sigmoid(score(TRUE_W, (6, 2)))
    print(f"Q7 P(pass): {p1:.3f} and {p2:.3f}; boundary {boundary_hours(TRUE_W):.2f} h; "
          f"odds ratios {math.exp(0.6):.2f} and {math.exp(1.1):.2f}")
    assert (round(p1, 3), round(p2, 3), round(boundary_hours(TRUE_W), 2)) == (0.182, 0.690, 4.67)
    losses = [-math.log(0.9), -math.log(0.4), -math.log(0.8), -math.log(0.05)]
    print(f"Q8 mean cross-entropy: {statistics.mean(losses):.2f}")
    assert round(statistics.mean(losses), 2) == 1.06
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Perceptron and logistic regression (standard library only).")
    ap.add_argument("command", choices=["separable", "noisy", "xor", "logistic", "map", "demo", "selftest"])
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return
    sections = {"separable": ("The perceptron on separable data", section_separable),
                "noisy": ("The perceptron on noisy data", section_noisy),
                "xor": ("The perceptron on XOR", section_xor),
                "logistic": ("Logistic regression", section_logistic),
                "map": ("A probability map", section_map)}
    if a.command in sections:
        sections[a.command][1]()
        return
    for i, (title, fn) in enumerate(sections.values()):
        print(("\n" if i else "") + f"== {title} ==")
        fn()


if __name__ == "__main__":
    main()
