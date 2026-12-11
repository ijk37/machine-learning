#!/usr/bin/env python3
"""
preprocess.py: a preprocessing toolkit built from scratch.

Standard library only. Each section can run on its own:

  python preprocess.py bins       equal-width, equal-frequency and entropy (MDL) binning
  python preprocess.py scale      min-max, z-score, log transform, and the leakage rule
  python preprocess.py encode     one-hot and ordinal encoding
  python preprocess.py sample     simple random versus stratified sampling
  python preprocess.py pca        principal components of the numeric attributes
  python preprocess.py prepare    fit on a training split, write output/ files
  python preprocess.py demo       all of the above, in order
  python preprocess.py selftest   check PCA against the worked example in the notes

Add --file other.csv to use another file with the same columns.
"""
import argparse
import csv
import math
import os
import random
import statistics
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

NUMERIC = ["age", "income", "months_member", "distance_km", "visits_per_month"]
NOMINAL = ["region"]
ORDINAL = {"plan": ["Basic", "Plus", "Premium"]}
TARGET = "churned"
SEED = 37


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for col in NUMERIC:
            r[col] = float(r[col])
    return rows


def column(rows, col):
    return [r[col] for r in rows]


def fmt(x, nd=1):
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


# ── Binning ─────────────────────────────────────────────────────────────────
def equal_width_edges(xs, k):
    lo, hi = min(xs), max(xs)
    w = (hi - lo) / k
    return [lo + i * w for i in range(1, k)]


def equal_frequency_edges(xs, k):
    s = sorted(xs)
    n = len(s)
    edges = []
    for i in range(1, k):
        j = round(i * n / k)
        edges.append((s[j - 1] + s[j]) / 2)
    return edges


def assign_bin(x, edges):
    for i, e in enumerate(edges):
        if x <= e:
            return i
    return len(edges)


def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    return -sum(c / n * math.log2(c / n) for c in Counter(labels).values())


def best_cut(pairs):
    """Best binary cut by information gain. pairs = sorted list of (x, label)."""
    labels = [y for _, y in pairs]
    base, n = entropy(labels), len(pairs)
    best = None
    for i in range(1, n):
        if pairs[i][0] == pairs[i - 1][0]:
            continue
        left, right = labels[:i], labels[i:]
        e = (len(left) * entropy(left) + len(right) * entropy(right)) / n
        gain = base - e
        if best is None or gain > best[0]:
            best = (gain, (pairs[i - 1][0] + pairs[i][0]) / 2, i)
    return best


def mdl_threshold(pairs, i):
    """Fayyad & Irani's MDL rule: the gain a cut must beat to pay for describing it."""
    labels = [y for _, y in pairs]
    left, right = labels[:i], labels[i:]
    n = len(labels)
    k, k1, k2 = len(set(labels)), len(set(left)), len(set(right))
    delta = math.log2(3 ** k - 2) - (k * entropy(labels) - k1 * entropy(left) - k2 * entropy(right))
    return (math.log2(n - 1) + delta) / n


def entropy_cuts(pairs, use_mdl=True, rejected=None):
    """Recursive binary splitting; stops when a bin is pure or (with MDL) a cut doesn't pay."""
    found = best_cut(pairs)
    if found is None or found[0] <= 0:
        return []
    gain, cut, i = found
    if use_mdl:
        threshold = mdl_threshold(pairs, i)
        if gain <= threshold:
            if rejected is not None:
                rejected.append((cut, gain, threshold, len(pairs)))
            return []
    return (entropy_cuts(pairs[:i], use_mdl, rejected) + [cut]
            + entropy_cuts(pairs[i:], use_mdl, rejected))


def describe_bins(xs, ys, edges, unit=""):
    groups = [[] for _ in range(len(edges) + 1)]
    for x, y in zip(xs, ys):
        groups[assign_bin(x, edges)].append(y)
    bounds = [-math.inf] + edges + [math.inf]
    for b, g in enumerate(groups):
        lo = "min" if b == 0 else fmt(bounds[b])
        hi = "max" if b == len(groups) - 1 else fmt(bounds[b + 1])
        churn = sum(1 for y in g if y == "Yes")
        rate = f"{churn / len(g):5.1%}" if g else "   - "
        bar = "#" * round(40 * len(g) / len(xs))
        print(f"   bin {b + 1}  ({lo:>7}, {hi:>7}]  n={len(g):>3}  churn {rate}  {bar}")


def section_bins(rows):
    print("== Binning ==")
    income, ys = column(rows, "income"), column(rows, TARGET)
    print("\nincome, equal width (k = 4): the two extreme incomes stretch the range")
    describe_bins(income, ys, equal_width_edges(income, 4))
    print("\nincome, equal frequency (k = 4): about 100 members per bin")
    describe_bins(income, ys, equal_frequency_edges(income, 4))
    visits = column(rows, "visits_per_month")
    pairs = sorted(zip(visits, ys))
    rejected = []
    cuts = entropy_cuts(pairs, rejected=rejected)
    print(f"\nvisits_per_month, supervised entropy binning with the MDL stopping rule")
    print(f"   cut points found: {', '.join(fmt(c) for c in cuts)}")
    describe_bins(visits, ys, cuts)
    for cut, gain, threshold, n in rejected:
        if n > 50:
            print(f"   next best cut {fmt(cut)} inside the bin of {n}: gain {gain:.4f} bits, "
                  f"below the MDL threshold {threshold:.4f}, so rejected")
    pairs = sorted(zip(column(rows, "age"), ys))
    print(f"   (for comparison, age gets {len(entropy_cuts(pairs))} cut points: "
          f"it says little about churn)")


# ── Scaling and transformation ──────────────────────────────────────────────
class MinMax:
    def fit(self, xs):
        self.lo, self.hi = min(xs), max(xs)
        return self

    def transform(self, xs):
        return [(x - self.lo) / (self.hi - self.lo) for x in xs]


class ZScore:
    def fit(self, xs):
        self.mu, self.sd = statistics.mean(xs), statistics.pstdev(xs)
        return self

    def transform(self, xs):
        return [(x - self.mu) / self.sd for x in xs]


def skewness(xs):
    mu = statistics.mean(xs)
    m2 = sum((x - mu) ** 2 for x in xs) / len(xs)
    m3 = sum((x - mu) ** 3 for x in xs) / len(xs)
    return m3 / m2 ** 1.5


def split(rows, test_fraction=0.25, seed=SEED):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = int(len(rows) * (1 - test_fraction))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def section_scale(rows):
    print("== Scaling and transformation ==")
    income, age = column(rows, "income"), column(rows, "age")
    mm = MinMax().fit(income).transform(income)
    zs = ZScore().fit(income).transform(income)
    q = statistics.quantiles(mm, n=4)
    print(f"\nincome min-max to [0, 1]: median member at {statistics.median(mm):.3f}; "
          f"middle half within [{q[0]:.3f}, {q[2]:.3f}]")
    p95 = statistics.quantiles(mm, n=20)[-1]
    print(f"   95% of members sit below {p95:.3f}: two extreme incomes use up most of the range")
    print(f"income z-score: mean {statistics.mean(zs):.2f}, sd {statistics.pstdev(zs):.2f}, "
          f"range [{min(zs):.2f}, {max(zs):.2f}]")
    print(f"age z-score: range [{min(ZScore().fit(age).transform(age)):.2f}, "
          f"{max(ZScore().fit(age).transform(age)):.2f}]  (now comparable with income)")

    logged = [math.log1p(x) for x in income]
    print(f"\nskewness of income: {skewness(income):.2f}   after log(1 + x): {skewness(logged):.2f}")
    lz = ZScore().fit(logged).transform(logged)
    print(f"log-income z-score range: [{min(lz):.2f}, {max(lz):.2f}]  "
          f"(the extremes are now about {max(lz):.1f} sd out, not {max(zs):.1f})")

    train, test = split(rows)
    tr, te = column(train, "income"), column(test, "income")
    right = MinMax().fit(tr)
    leak = MinMax().fit(tr + te)
    print(f"\nthe leakage rule: fit the scaler on the {len(train)} training rows only")
    print(f"   income training range [{fmt(right.lo)}, {fmt(right.hi)}]; "
          f"test range [{fmt(min(te))}, {fmt(max(te))}]")
    t = right.transform(te)
    outside = sum(1 for x in t if x < 0 or x > 1)
    print(f"   scaled test values span [{min(t):.3f}, {max(t):.3f}]; "
          f"{outside} fall outside [0, 1], and that is correct")
    print(f"   fitting on all {len(rows)} rows instead would set max = {fmt(leak.hi)} from a test "
          f"record: the test set leaks into training")


# ── Encoding ────────────────────────────────────────────────────────────────
def one_hot(rows, col):
    values = sorted(set(column(rows, col)))
    return values, [[1 if r[col] == v else 0 for v in values] for r in rows]


def euclid(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def section_encode(rows):
    print("== Encoding ==")
    values, coded = one_hot(rows, "region")
    print(f"\nregion one-hot: 1 column → {len(values)} columns: {', '.join('region_' + v for v in values)}")
    for r, c in list(zip(rows, coded))[:4]:
        print(f"   {r['member_id']}  {r['region']:<8} → {c}")
    a = 0
    b = next(i for i, r in enumerate(rows) if r["region"] != rows[a]["region"])
    print(f"   distance between {rows[a]['region']} and {rows[b]['region']}: "
          f"{euclid(coded[a], coded[b]):.3f} (√2), the same for every pair of regions")
    codes = {v: i + 1 for i, v in enumerate(values)}
    pairs = [(a, b, abs(codes[a] - codes[b])) for i, a in enumerate(values) for b in values[i + 1:]]
    print(f"   with integer codes 1–{len(values)} instead, distances range from "
          f"{min(p[2] for p in pairs)} to {max(p[2] for p in pairs)}: "
          f"{pairs[0][0]}–{pairs[0][1]} = {pairs[0][2]} but {pairs[3][0]}–{pairs[3][1]} = {pairs[3][2]}")
    order = ORDINAL["plan"]
    print(f"\nplan ordinal mapping: " + ", ".join(f"{v} → {i}" for i, v in enumerate(order))
          + "  (order is real; equal gaps are an assumption)")
    rate = {}
    for v in order:
        g = [r for r in rows if r["plan"] == v]
        rate[v] = sum(r[TARGET] == "Yes" for r in g) / len(g)
    print("   churn rate by plan: " + ", ".join(f"{v} {rate[v]:.1%}" for v in order))


# ── Sampling ────────────────────────────────────────────────────────────────
def stratified_sample(rows, n, key, rng):
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    out = []
    for g in groups.values():
        out += rng.sample(g, round(n * len(g) / len(rows)))
    return out


def section_sample(rows, n=40, reps=1000):
    print("== Sampling ==")
    true_rate = sum(r[TARGET] == "Yes" for r in rows) / len(rows)
    rng = random.Random(SEED)
    simple = [sum(r[TARGET] == "Yes" for r in rng.sample(rows, n)) / n for _ in range(reps)]
    strat = [sum(r[TARGET] == "Yes" for r in stratified_sample(rows, n, TARGET, rng)) / n
             for _ in range(reps)]
    print(f"\nchurn rate in all {len(rows)} members: {true_rate:.1%}")
    print(f"{reps} samples of {n} members ({n / len(rows):.0%}) each:")
    for name, est in (("simple random", simple), ("stratified", strat)):
        low = sum(1 for e in est if abs(e - true_rate) > 0.10)
        print(f"   {name:<14} mean {statistics.mean(est):.1%}   sd {statistics.pstdev(est):.1%}   "
              f"range {min(est):.1%}–{max(est):.1%}   off by > 10 points: {low / reps:.1%}")
    def rare(r):
        return r["plan"] == "Premium" and r[TARGET] == "Yes"
    small = [r for r in rows if rare(r)]
    miss = sum(1 for _ in range(reps) if not any(rare(r) for r in rng.sample(rows, n)))
    print(f"\na rare group (Premium members who churned: {len(small)} of {len(rows)}) is missing "
          f"entirely from {miss / reps:.1%} of simple random samples of {n}")


# ── PCA ─────────────────────────────────────────────────────────────────────
def covariance_matrix(data):
    n, d = len(data), len(data[0])
    means = [sum(row[j] for row in data) / n for j in range(d)]
    return [[sum((row[i] - means[i]) * (row[j] - means[j]) for row in data) / (n - 1)
             for j in range(d)] for i in range(d)]


def jacobi_eigen(a, sweeps=100):
    """Eigenvalues and eigenvectors of a symmetric matrix by Jacobi rotations."""
    n = len(a)
    a = [row[:] for row in a]
    v = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-20:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
                t = (1 if theta >= 0 else -1) / (abs(theta) + math.sqrt(theta * theta + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):                     # columns p and q
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):                     # rows p and q
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    pairs = []
    for j in range(n):
        vec = [v[i][j] for i in range(n)]
        if max(vec, key=abs) < 0:                      # a stable sign for printing
            vec = [-x for x in vec]
        pairs.append((a[j][j], vec))
    return sorted(pairs, key=lambda p: -p[0])


def pca(data):
    pairs = jacobi_eigen(covariance_matrix(data))
    total = sum(val for val, _ in pairs)
    return [(val, val / total, vec) for val, vec in pairs]


def section_pca(rows):
    print("== PCA ==")
    cols = ["age", "income", "months_member", "distance_km", "visits_per_month"]
    zs = []
    for col in cols:
        xs = column(rows, col)
        if col == "income":
            xs = [math.log1p(x) for x in xs]
        zs.append(ZScore().fit(xs).transform(xs))
    data = [list(t) for t in zip(*zs)]
    comps = pca(data)
    print(f"\n{len(cols)} standardized attributes (income logged first): "
          + ", ".join(cols))
    cum = 0.0
    print("   comp  eigenvalue  explained  cumulative   loadings (" + ", ".join(c[:6] for c in cols) + ")")
    for i, (val, share, vec) in enumerate(comps):
        cum += share
        load = "  ".join(f"{x:+.2f}" for x in vec)
        print(f"   PC{i + 1}   {val:9.3f}  {share:8.1%}  {cum:9.1%}     {load}")
    raw = [[r[c] for c in cols] for r in rows]
    top = pca(raw)[0]
    big = cols[max(range(len(cols)), key=lambda j: abs(top[2][j]))]
    print(f"\nwithout standardizing, PC1 explains {top[1]:.1%} of the variance and is "
          f"{abs(max(top[2], key=abs)):.3f} × {big}: the attribute with the largest units wins")


# ── Prepare: a whole pipeline fitted on training data ──────────────────────
def section_prepare(rows):
    print("== Prepare: fit on training data, apply to both ==")
    train, test = split(rows)
    values = sorted(set(column(train, "region")))
    scalers = {}
    for col in NUMERIC:
        xs = column(train, col)
        if col == "income":
            xs = [math.log1p(x) for x in xs]
        scalers[col] = ZScore().fit(xs)

    def encode(r):
        out = {"member_id": r["member_id"]}
        for col in NUMERIC:
            x = math.log1p(r[col]) if col == "income" else r[col]
            out[("log_" if col == "income" else "") + col + "_z"] = round(scalers[col].transform([x])[0], 4)
        out["plan_rank"] = ORDINAL["plan"].index(r["plan"])
        for v in values:
            out["region_" + v] = int(r["region"] == v)
        out[TARGET] = r[TARGET]
        return out

    os.makedirs("output", exist_ok=True)
    for name, part in (("train", train), ("test", test)):
        enc = [encode(r) for r in part]
        path = os.path.join("output", f"members_{name}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(enc[0].keys()))
            w.writeheader()
            w.writerows(enc)
        print(f"   wrote {path}: {len(enc)} rows × {len(enc[0])} columns")
    print("   scalers fitted on training rows only: "
          + ", ".join(f"{('log_' if c == 'income' else '') + c} μ={fmt(s.mu, 2)} σ={fmt(s.sd, 2)}"
                      for c, s in list(scalers.items())[:2]) + ", …")


def selftest():
    data = [[1, 2], [2, 4], [3, 5], [4, 4], [5, 5]]
    comps = pca(data)
    (l1, s1, v1), (l2, _, _) = comps
    print(f"notes example: eigenvalues {l1:.2f} and {l2:.2f}; PC1 ≈ ({v1[0]:.2f}, {v1[1]:.2f}); "
          f"explains {s1:.1%}")
    assert abs(l1 - 3.58) < 0.01 and abs(l2 - 0.42) < 0.01
    assert abs(v1[0] - 0.81) < 0.01 and abs(v1[1] - 0.58) < 0.01
    pairs = sorted(zip([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], list("NNNNYYYYNN")))
    cuts = entropy_cuts(pairs, use_mdl=False)
    print(f"notes' 10-value binning example: cuts {cuts} without a stopping rule; "
          f"MDL keeps {len(entropy_cuts(pairs))} (10 values are too few to pay for a cut)")
    assert cuts == [4.5, 8.5]
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Preprocessing toolkit (standard library only).")
    ap.add_argument("section", choices=["bins", "scale", "encode", "sample", "pca", "prepare",
                                        "demo", "selftest"])
    ap.add_argument("--file", default="members.csv")
    args = ap.parse_args()
    if args.section == "selftest":
        selftest()
        return
    rows = load(args.file)
    sections = {"bins": section_bins, "scale": section_scale, "encode": section_encode,
                "sample": section_sample, "pca": section_pca, "prepare": section_prepare}
    order = list(sections) if args.section == "demo" else [args.section]
    for i, name in enumerate(order):
        if i:
            print()
        sections[name](rows)


if __name__ == "__main__":
    main()
