#!/usr/bin/env python3
"""
regression.py: linear regression from scratch, three ways.

Standard library only.

  python regression.py simple      rent ~ size by least squares; residuals; the outlier effect
  python regression.py multiple    all five attributes by the normal equations; test-set metrics
  python regression.py gd          gradient descent on raw versus standardized inputs
  python regression.py sgd         batch versus mini-batch versus stochastic gradient descent
  python regression.py poly        polynomial degree versus training and test error
  python regression.py demo        all of the above
  python regression.py selftest    check the code against the Module 09 exercises
"""
import argparse
import csv
import math
import random
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37
FEATURES = ["size_m2", "distance_km", "age_years", "floor", "balcony"]
PENTHOUSES = {"A045", "A046"}        # the two luxury outliers that `simple` exposes


def load(path="apartments.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [([float(r[c]) for c in FEATURES], float(r["rent"]), r["apartment"]) for r in rows]


def split(data, test_fraction=1 / 3, seed=SEED):
    idx = list(range(len(data)))
    random.Random(seed).shuffle(idx)
    cut = round(len(data) * (1 - test_fraction))
    return [data[i] for i in idx[:cut]], [data[i] for i in idx[cut:]]


# ── Metrics ─────────────────────────────────────────────────────────────────
def regression_metrics(y, yhat):
    n = len(y)
    res = [a - b for a, b in zip(y, yhat)]
    sse = sum(r * r for r in res)
    ybar = statistics.mean(y)
    sst = sum((a - ybar) ** 2 for a in y)
    return {"SSE": sse, "MSE": sse / n, "RMSE": math.sqrt(sse / n),
            "MAE": sum(abs(r) for r in res) / n, "R2": 1 - sse / sst}


def show_metrics(m, prefix="   "):
    return (f"{prefix}RMSE {m['RMSE']:,.1f}   MAE {m['MAE']:,.1f}   R² {m['R2']:.3f}")


# ── Least squares ───────────────────────────────────────────────────────────
def simple_fit(xs, ys):
    xbar, ybar = statistics.mean(xs), statistics.mean(ys)
    sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    sxx = sum((x - xbar) ** 2 for x in xs)
    w1 = sxy / sxx
    return ybar - w1 * xbar, w1


def solve(a, b):
    """Solve a·x = b by Gaussian elimination with partial pivoting."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def normal_equations(X, y):
    """w = (XᵀX)⁻¹ Xᵀy, with a column of ones added for the intercept."""
    A = [[1.0] + list(row) for row in X]
    d = len(A[0])
    xtx = [[sum(A[k][i] * A[k][j] for k in range(len(A))) for j in range(d)] for i in range(d)]
    xty = [sum(A[k][i] * y[k] for k in range(len(A))) for i in range(d)]
    return solve(xtx, xty)


def predict(w, x):
    return w[0] + sum(wi * xi for wi, xi in zip(w[1:], x))


# ── Gradient descent ────────────────────────────────────────────────────────
def mse(w, X, y):
    return sum((yi - predict(w, xi)) ** 2 for xi, yi in zip(X, y)) / len(y)


def gd_step(w, X, y, lr):
    n = len(y)
    res = [yi - predict(w, xi) for xi, yi in zip(X, y)]
    g0 = -2 / n * sum(res)
    grads = [g0] + [-2 / n * sum(r * xi[j] for r, xi in zip(res, X)) for j in range(len(X[0]))]
    return [wi - lr * gi for wi, gi in zip(w, grads)]


def standardize(X, stats=None):
    cols = list(zip(*X))
    if stats is None:
        stats = [(statistics.mean(c), statistics.pstdev(c)) for c in cols]
    return [[(v - m) / s for v, (m, s) in zip(row, stats)] for row in X], stats


def run_gd(X, y, lr, target, max_epochs=5000):
    """Epochs until MSE is within 1% of the least-squares optimum, or why it failed."""
    w = [0.0] * (len(X[0]) + 1)
    for epoch in range(1, max_epochs + 1):
        w = gd_step(w, X, y, lr)
        m = mse(w, X, y)
        if not math.isfinite(m) or m > 1e15:
            return "diverged", epoch, w
        if m <= target * 1.01:
            return "converged", epoch, w
    return "not yet", max_epochs, w


# ── Sections ────────────────────────────────────────────────────────────────
def section_simple(data):
    xs = [x[0] for x, _, _ in data]
    ys = [y for _, y, _ in data]
    w0, w1 = simple_fit(xs, ys)
    m = regression_metrics(ys, [w0 + w1 * x for x in xs])
    print(f"rent ~ size, all {len(data)} apartments:  ŷ = {w0:,.1f} + {w1:.2f} × size_m2")
    print(show_metrics(m) + f"   (each extra m² is associated with ${w1:.2f} more rent)")
    res = sorted(((y - (w0 + w1 * x[0]), name, x[0], y) for x, y, name in data), reverse=True)
    print("   largest residuals: " + "; ".join(f"{n} ({s:.0f} m², ${y:,.0f}) {r:+,.0f}" for r, n, s, y in res[:3]))
    keep = [(x, y, n) for x, y, n in data if n not in PENTHOUSES]
    xs2, ys2 = [x[0] for x, _, _ in keep], [y for _, y, _ in keep]
    v0, v1 = simple_fit(xs2, ys2)
    m2 = regression_metrics(ys2, [v0 + v1 * x for x in xs2])
    print(f"without the two penthouses:  ŷ = {v0:,.1f} + {v1:.2f} × size_m2")
    print(show_metrics(m2))
    print(f"   including the two penthouses changes the slope by {w1 - v1:+.2f}, RMSE by "
          f"{m['RMSE'] - m2['RMSE']:+.1f} and MAE by only {m['MAE'] - m2['MAE']:+.1f}")


def section_multiple(data):
    clean = [d for d in data if d[2] not in PENTHOUSES]
    train, test = split(clean)
    X, y = [x for x, _, _ in train], [t for _, t, _ in train]
    w = normal_equations(X, y)
    print(f"all five attributes, normal equations, {len(train)} training / {len(test)} test apartments "
          f"(penthouses removed):")
    print(f"   ŷ = {w[0]:,.1f}" + "".join(f" {'+' if c >= 0 else '−'} {abs(c):.2f}·{n}" for c, n in zip(w[1:], FEATURES)))
    print(f"   (the data were generated with 400 + 14·size − 35·distance − 6·age + 20·floor + 120·balcony, "
          f"noise sd 110)")
    tr = regression_metrics(y, [predict(w, x) for x in X])
    te = regression_metrics([t for _, t, _ in test], [predict(w, x) for x, _, _ in test])
    print("   training:" + show_metrics(tr, " "))
    print("   test:    " + show_metrics(te, " "))
    base = statistics.mean(y)
    tb = regression_metrics([t for _, t, _ in test], [base] * len(test))
    print(f"   predicting the training mean (${base:,.0f}) for everyone: test RMSE {tb['RMSE']:,.1f}, R² {tb['R2']:.3f}")
    return w


def section_gd(data):
    clean = [d for d in data if d[2] not in PENTHOUSES]
    train, _ = split(clean)
    X, y = [x for x, _, _ in train], [t for _, t, _ in train]
    best = mse(normal_equations(X, y), X, y)
    Z, _ = standardize(X)
    print(f"gradient descent to within 1% of the least-squares MSE ({best:,.0f}), at most 5,000 epochs:")
    print("   inputs         learning rate   result")
    for name, data_x, rates in (("raw", X, [1e-3, 1e-4, 1e-5, 1e-6]),
                                ("standardized", Z, [1.0, 0.5, 0.1, 0.01])):
        for lr in rates:
            status, epochs, w = run_gd(data_x, y, lr, best)
            if status == "converged":
                text = f"converged in {epochs:,} epochs"
            elif status == "diverged":
                text = f"diverged (MSE blew up by epoch {epochs})"
            else:
                text = f"not converged after {epochs:,} epochs: MSE {mse(w, data_x, y):,.0f}"
            print(f"   {name:<14} {lr:<14g}  {text}")
    print("   raw sizes reach 160 while balcony is 0 or 1: the error bowl is a long, narrow valley,")
    print("   so any rate small enough not to diverge along size crawls along the other directions")


def section_sgd(data, epochs=(1, 2, 5, 10, 20)):
    clean = [d for d in data if d[2] not in PENTHOUSES]
    train, _ = split(clean)
    X, y = [x for x, _, _ in train], [t for _, t, _ in train]
    Z, _ = standardize(X)
    best = mse(normal_equations(Z, y), Z, y)
    rng = random.Random(SEED)
    print(f"training MSE after each epoch (standardized inputs; least-squares optimum {best:,.0f}):")
    print("   method                         updates/epoch  " + "  ".join(f"{'epoch ' + str(e):>8}" for e in epochs))
    for name, batch, lr in ((f"batch (all {len(y)})", len(y), 0.1), ("mini-batch of 16", 16, 0.05),
                            ("stochastic (1 at a time)", 1, 0.005)):
        w = [0.0] * (len(Z[0]) + 1)
        idx = list(range(len(y)))
        out = []
        for e in range(1, max(epochs) + 1):
            rng.shuffle(idx)
            for s in range(0, len(idx), batch):
                part = idx[s:s + batch]
                w = gd_step(w, [Z[i] for i in part], [y[i] for i in part], lr)
            if e in epochs:
                out.append(mse(w, Z, y))
        per = math.ceil(len(y) / batch)
        print(f"   {name:<30} {per:>13}  " + "  ".join(f"{m:>8,.0f}" for m in out))
    print("   more, noisier updates per epoch get close sooner; batch takes the steadiest path")


def load_energy(path="energy.csv"):
    """The first 120 days are a pool to draw training sets from; the last 100 are test days."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pts = [(float(r["temperature_c"]), float(r["energy_kwh"])) for r in rows]
    return pts[:120], pts[120:]


def poly_features(t, degree):
    u = (t - 16.5) / 21.5                         # rescale −5…38 °C to about −1…1
    return [u ** p for p in range(1, degree + 1)]


def section_poly(n_train=15, reps=50):
    pool, test = load_energy()
    rng = random.Random(SEED)
    draws = [rng.sample(pool, n_train) for _ in range(reps)]
    print(f"energy use against temperature: {reps} training sets of {n_train} days, "
          f"each tested on the same {len(test)} days")
    print("   degree  median train RMSE  median test RMSE   (# = test RMSE, capped at 60)")
    rows = []
    for d in range(1, 10):
        trs, tes = [], []
        for train in draws:
            X = [poly_features(t, d) for t, _ in train]
            w = normal_equations(X, [e for _, e in train])
            trs.append(regression_metrics([e for _, e in train], [predict(w, x) for x in X])["RMSE"])
            tes.append(regression_metrics([e for _, e in test],
                                          [predict(w, poly_features(t, d)) for t, _ in test])["RMSE"])
        tr, te = statistics.median(trs), statistics.median(tes)
        rows.append((d, tr, te))
        print(f"   {d:>6}  {tr:>17.2f}  {te:>16.2f}   " + "#" * min(60, round(te)))
    best = min(rows, key=lambda r: r[2])
    print(f"   best at degree {best[0]} (the data are quadratic plus noise with sd 6): past it, "
          f"training error keeps falling while test error climbs")


def selftest():
    w0, w1 = simple_fit([1, 2, 4, 5, 8], [4, 6, 7, 10, 13])
    print(f"Q1: w1 {w1:.3f}, w0 {w0:.3f}, ŷ(6) {w0 + 6 * w1:.2f}")
    assert (round(w1, 3), round(w0, 3), round(w0 + 6 * w1, 2)) == (1.267, 2.933, 10.53)
    m = regression_metrics([4, 6, 7, 10, 13], [w0 + w1 * x for x in [1, 2, 4, 5, 8]])
    print("Q2: " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()))
    assert [round(m[k], 3) for k in ("SSE", "MSE", "RMSE", "MAE", "R2")] == [1.867, 0.373, 0.611, 0.507, 0.963]
    w = normal_equations([[1], [2], [4], [5], [8]], [4, 6, 7, 10, 13])
    assert abs(w[0] - w0) < 1e-9 and abs(w[1] - w1) < 1e-9
    X, y = [[1], [2], [3]], [3, 5, 7]
    w = gd_step([0.0, 0.0], X, y, 0.1)
    print(f"Q4: one batch step → ({w[0]:.3f}, {w[1]:.3f}); MSE {mse([0, 0], X, y):.2f} → {mse(w, X, y):.3f}")
    assert (round(w[0], 3), round(w[1], 3), round(mse(w, X, y), 3)) == (1.0, 2.267, 0.332)
    print("normal equations agree with the Q1 formulas; selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Linear regression lab (standard library only).")
    ap.add_argument("command", choices=["simple", "multiple", "gd", "sgd", "poly", "demo", "selftest"])
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return
    data = load()
    sections = {"simple": lambda: section_simple(data), "multiple": lambda: section_multiple(data),
                "gd": lambda: section_gd(data), "sgd": lambda: section_sgd(data), "poly": section_poly}
    if a.command in sections:
        sections[a.command]()
        return
    titles = {"simple": "Simple regression", "multiple": "Multiple regression",
              "gd": "Gradient descent: raw versus standardized", "sgd": "Batch, mini-batch, stochastic",
              "poly": "Polynomial degree and overfitting"}
    for i, (key, fn) in enumerate(sections.items()):
        print(("\n" if i else "") + f"== {titles[key]} ==")
        fn()


if __name__ == "__main__":
    main()
