#!/usr/bin/env python3
"""
study.py: a fair comparison of seven classifiers on one dataset.

Standard library only. By default it studies screening.csv (500 invented patients);
point it at any CSV with a class column to run the same study on other data.

  python study.py describe     the data: class balance, attributes, missing values
  python study.py compare      seven models under repeated stratified 10-fold CV, five metrics
  python study.py threshold    choosing a screening threshold from out-of-fold predictions
  python study.py tune         nested CV: choosing k for k-NN without touching the test folds
  python study.py explain      the logistic model and the tree, fitted to all the data
  python study.py demo         all of the above
  python study.py selftest     checks on the folds, the metrics and the models

Options:
  --data FILE --target COLUMN   another dataset (default: screening.csv, class column diabetes)
  --positive VALUE              the class value counted as positive (default: the rarer value)
  --repeats N                   how many times to repeat 10-fold CV (default 3)
"""
import argparse
import bisect
import csv
import heapq
import itertools
import math
import random
import statistics
import sys
from operator import mul

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37
MISSING = {"", "?", "NA", "N/A", "na", "null"}
METRICS = ["accuracy", "precision", "recall", "F1", "AUC"]


def sigmoid(t):
    if t >= 0:
        return 1 / (1 + math.exp(-t))
    e = math.exp(t)
    return e / (1 + e)


def dot(u, v):
    return sum(map(mul, u, v))


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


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


# ── Data ────────────────────────────────────────────────────────────────────
class Dataset:
    """Reads a CSV, decides which columns are numeric and which nominal, and drops identifier columns."""

    def __init__(self, path, target, positive=None):
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows or target not in rows[0]:
            sys.exit(f"{path}: no class column named {target!r}")
        labels = [r[target].strip() for r in rows]
        if positive is None:
            positive = min(sorted(set(labels)), key=labels.count)
        if positive not in labels:
            sys.exit(f"{path}: the class column {target!r} never has the value {positive!r}")
        self.path, self.target, self.positive = path, target, positive
        self.numeric, self.nominal, self.dropped = [], [], []
        for c in rows[0]:
            if c == target:
                continue
            vals = [r[c].strip() for r in rows if r[c].strip() not in MISSING]
            if vals and all(is_number(v) for v in vals):
                self.numeric.append(c)
            elif len(set(vals)) > 0.5 * len(rows):
                self.dropped.append(c)                 # a different value in almost every record
            else:
                self.nominal.append(c)
        self.records = []
        for r in rows:
            rec = {}
            for c in self.numeric + self.nominal:
                v = r[c].strip()
                rec[c] = None if v in MISSING else (float(v) if c in self.numeric else v)
            self.records.append(rec)
        self.labels = [1 if v == positive else 0 for v in labels]
        self.levels = {}                               # the most common level first: the reference level
        for c in self.nominal:
            vals = [rec[c] for rec in self.records if rec[c] is not None]
            self.levels[c] = sorted(set(vals), key=lambda v: (-vals.count(v), v))


class Prep:
    """Imputation, standardization and one-hot coding, fitted on the training records only."""

    def __init__(self, ds, records):
        self.ds = ds
        self.fill_value = {}
        for c in ds.numeric:
            vals = [r[c] for r in records if r[c] is not None]
            self.fill_value[c] = statistics.median(vals) if vals else 0.0
        for c in ds.nominal:
            vals = [r[c] for r in records if r[c] is not None]
            self.fill_value[c] = max(sorted(set(vals)), key=vals.count) if vals else ds.levels[c][0]
        filled = [self.fill(r) for r in records]
        self.mean = {c: statistics.mean(r[c] for r in filled) for c in ds.numeric}
        self.sd = {c: statistics.pstdev([r[c] for r in filled]) or 1.0 for c in ds.numeric}

    def fill(self, r):
        return {c: (self.fill_value[c] if v is None else v) for c, v in r.items()}

    def vector(self, r):
        r = self.fill(r)
        v = [(r[c] - self.mean[c]) / self.sd[c] for c in self.ds.numeric]
        for c in self.ds.nominal:
            v.extend(1.0 if r[c] == lv else 0.0 for lv in self.ds.levels[c][1:])
        return v

    def names(self):
        out = list(self.ds.numeric)
        for c in self.ds.nominal:
            out += [f"{c} = {lv}" for lv in self.ds.levels[c][1:]]
        return out


# ── The seven models: fit(records, labels, prep) and proba(record) = P(positive) ──
class ZeroR:
    name = "ZeroR"

    def fit(self, recs, ys, prep):
        self.p = sum(ys) / len(ys)
        return self

    def proba(self, r):
        return self.p


class OneR:
    """Holte's 1R: the one attribute whose rule (a class per value or range) makes the fewest errors."""
    name = "1R"

    def key(self, c, v):
        if v is None:
            return "missing"
        return bisect.bisect_right(self.cuts[c], v) if c in self.cuts else v

    def fit(self, recs, ys, prep):
        ds = prep.ds
        self.cuts = {}
        for c in ds.numeric:                           # six equal-frequency ranges per numeric attribute
            vals = sorted(r[c] for r in recs if r[c] is not None)
            self.cuts[c] = sorted({vals[len(vals) * q // 6] for q in range(1, 6)}) if vals else []
        best = None
        for c in ds.numeric + ds.nominal:
            counts = {}
            for r, y in zip(recs, ys):
                counts.setdefault(self.key(c, r[c]), [0, 0])[y] += 1
            errors = sum(min(n) for n in counts.values())
            if best is None or errors < best[0]:
                best = (errors, c, counts)
        self.errors, self.attr, self.counts = best
        self.prior = sum(ys) / len(ys)
        return self

    def proba(self, r):
        n = self.counts.get(self.key(self.attr, r[self.attr]))
        return (n[1] + 1) / (sum(n) + 2) if n else self.prior


def entropy(pos, n):
    if pos in (0, n):
        return 0.0
    p = pos / n
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


class Tree:
    """A binary tree grown by information gain: numeric tests x ≤ t, nominal tests x = v."""
    name = "Decision tree"

    def __init__(self, max_depth=4, min_leaf=10):
        self.max_depth, self.min_leaf = max_depth, min_leaf

    def fit(self, recs, ys, prep):
        self.prep = prep
        self.root = self.grow([prep.fill(r) for r in recs], list(ys), 0)
        return self

    def grow(self, rows, ys, depth):
        n, pos = len(ys), sum(ys)
        node = {"p": (pos + 1) / (n + 2), "n": n, "pos": pos}     # Laplace-corrected leaf estimate
        if depth == self.max_depth or pos in (0, n) or n < 2 * self.min_leaf:
            return node
        test = self.best_test(rows, ys, entropy(pos, n))
        if test is None:
            return node
        go = [self.passes(test, r) for r in rows]
        node["test"] = test
        node["yes"] = self.grow([r for r, g in zip(rows, go) if g], [y for y, g in zip(ys, go) if g], depth + 1)
        node["no"] = self.grow([r for r, g in zip(rows, go) if not g], [y for y, g in zip(ys, go) if not g], depth + 1)
        return node

    @staticmethod
    def passes(test, r):
        c, kind, v = test
        return r[c] <= v if kind == "num" else r[c] == v

    def best_test(self, rows, ys, h):
        n, m, total = len(ys), self.min_leaf, sum(ys)
        best, best_gain = None, 1e-9
        for c in self.prep.ds.numeric:
            pairs = sorted(zip((r[c] for r in rows), ys))
            pos = 0
            for i in range(1, n):
                pos += pairs[i - 1][1]
                if i < m or n - i < m or pairs[i][0] == pairs[i - 1][0]:
                    continue
                gain = h - (i * entropy(pos, i) + (n - i) * entropy(total - pos, n - i)) / n
                if gain > best_gain:
                    best_gain, best = gain, (c, "num", (pairs[i - 1][0] + pairs[i][0]) / 2)
        for c in self.prep.ds.nominal:
            for v in self.prep.ds.levels[c]:
                inside = [y for r, y in zip(rows, ys) if r[c] == v]
                k, pk = len(inside), sum(inside)
                if k < m or n - k < m:
                    continue
                gain = h - (k * entropy(pk, k) + (n - k) * entropy(total - pk, n - k)) / n
                if gain > best_gain:
                    best_gain, best = gain, (c, "nom", v)
        return best

    def proba(self, r):
        r = self.prep.fill(r)
        node = self.root
        while "test" in node:
            node = node["yes"] if self.passes(node["test"], r) else node["no"]
        return node["p"]

    def show(self, pad="   "):
        lines = []

        def walk(node, indent):
            c, kind, v = node["test"]
            if kind == "num":
                tests = (f"{c} ≤ {v:g}", f"{c} > {v:g}")
            else:
                others = [lv for lv in self.prep.ds.levels[c] if lv != v]
                tests = (f"{c} = {v}", f"{c} = {others[0]}" if len(others) == 1 else f"{c} ≠ {v}")
            for text, child in zip(tests, (node["yes"], node["no"])):
                if "test" in child:
                    lines.append(f"{indent}{text}")
                    walk(child, indent + "│  ")
                else:
                    lines.append(f"{indent}{text}: p = {child['p']:.2f}  ({child['pos']} of {child['n']})")

        if "test" in self.root:
            walk(self.root, pad)
        return lines


class NaiveBayes:
    """Gaussian densities for numeric attributes, Laplace-smoothed frequencies for nominal ones."""
    name = "Naive Bayes"

    def fit(self, recs, ys, prep):
        ds = self.ds = prep.ds
        n1 = sum(ys)
        self.log_prior = math.log(n1 / (len(ys) - n1))
        self.gauss, self.freq = {}, {}
        for c in ds.numeric:
            for k in (0, 1):
                vals = [r[c] for r, y in zip(recs, ys) if y == k and r[c] is not None]
                self.gauss[c, k] = (statistics.mean(vals), max(statistics.stdev(vals), 1e-6))
        for c in ds.nominal:
            for k in (0, 1):
                vals = [r[c] for r, y in zip(recs, ys) if y == k and r[c] is not None]
                for lv in ds.levels[c]:
                    self.freq[c, k, lv] = (vals.count(lv) + 1) / (len(vals) + len(ds.levels[c]))
        return self

    def proba(self, r):
        """P(positive | r) from the log odds; a missing attribute is simply left out."""
        t = self.log_prior
        for c in self.ds.numeric:
            if r[c] is not None:
                (m1, s1), (m0, s0) = self.gauss[c, 1], self.gauss[c, 0]
                t += math.log(s0 / s1) - 0.5 * ((r[c] - m1) / s1) ** 2 + 0.5 * ((r[c] - m0) / s0) ** 2
        for c in self.ds.nominal:
            if r[c] is not None:
                t += math.log(self.freq[c, 1, r[c]] / self.freq[c, 0, r[c]])
        return sigmoid(t)


class KNN:
    """Majority of the k nearest training records (Euclidean distance on the prepared vectors)."""

    def __init__(self, k=15):
        self.k = k
        self.name = f"k-NN (k = {k})"

    def fit(self, recs, ys, prep):
        self.prep, self.ys = prep, ys
        self.X = [prep.vector(r) for r in recs]
        return self

    def proba(self, r):
        v = self.prep.vector(r)
        near = heapq.nsmallest(self.k, ((sum((a - b) ** 2 for a, b in zip(v, x)), i) for i, x in enumerate(self.X)))
        return sum(self.ys[i] for _, i in near) / self.k


def irls(X, ys, ridge=1.0, iterations=30):
    """Newton's method (iteratively reweighted least squares) for L2-penalized logistic regression.
    X includes a leading column of ones; the intercept is not penalized."""
    d = len(X[0])
    w = [0.0] * d
    for _ in range(iterations):
        p = [sigmoid(dot(w, x)) for x in X]
        s = [pi * (1 - pi) for pi in p]
        g = [sum(x[j] * (y - pi) for x, y, pi in zip(X, ys, p)) - (ridge * w[j] if j else 0.0) for j in range(d)]
        H = [[sum(x[i] * x[j] * si for x, si in zip(X, s)) + (ridge if i == j and i else 0.0)
              for j in range(d)] for i in range(d)]
        step = solve(H, g)
        w = [a + b for a, b in zip(w, step)]
        if max(map(abs, step)) < 1e-8:
            break
    return w


class Logistic:
    name = "Logistic regression"

    def __init__(self, ridge=1.0):
        self.ridge = ridge

    def fit(self, recs, ys, prep):
        self.prep = prep
        self.w = irls([[1.0] + prep.vector(r) for r in recs], ys, self.ridge)
        return self

    def proba(self, r):
        return sigmoid(dot(self.w, [1.0] + self.prep.vector(r)))


class NeuralNet:
    """One hidden layer of tanh units and a sigmoid output, trained on cross-entropy by mini-batch
    gradient descent with momentum and a little weight decay."""

    def __init__(self, hidden=8, epochs=60, lr=0.05, momentum=0.9, batch=16, decay=1e-3, seed=SEED):
        self.hidden, self.epochs, self.lr, self.momentum = hidden, epochs, lr, momentum
        self.batch, self.decay, self.seed = batch, decay, seed
        self.name = f"Neural network ({hidden} hidden)"

    def fit(self, recs, ys, prep):
        self.prep = prep
        X = [prep.vector(r) for r in recs]
        n_in, H = len(X[0]), self.hidden
        rng = random.Random(self.seed)
        sd1, sd2 = math.sqrt(2 / (n_in + H)), math.sqrt(2 / (H + 1))       # Xavier initialization
        W1 = [[rng.gauss(0, sd1) for _ in range(n_in)] for _ in range(H)]
        b1, W2, b2 = [0.0] * H, [rng.gauss(0, sd2) for _ in range(H)], 0.0
        vW1, vb1, vW2, vb2 = [[0.0] * n_in for _ in range(H)], [0.0] * H, [0.0] * H, 0.0
        mo, idx = self.momentum, list(range(len(X)))
        for _ in range(self.epochs):
            rng.shuffle(idx)
            for s in range(0, len(idx), self.batch):
                part = idx[s:s + self.batch]
                gW1, gb1, gW2, gb2 = [[0.0] * n_in for _ in range(H)], [0.0] * H, [0.0] * H, 0.0
                for i in part:
                    x = X[i]
                    h = [math.tanh(b + dot(row, x)) for row, b in zip(W1, b1)]
                    d2 = sigmoid(b2 + dot(W2, h)) - ys[i]                  # output δ
                    gW2 = [g + d2 * hv for g, hv in zip(gW2, h)]
                    gb2 += d2
                    for j in range(H):
                        dj = d2 * W2[j] * (1 - h[j] * h[j])                 # hidden δ (tanh)
                        gW1[j] = [g + dj * xv for g, xv in zip(gW1[j], x)]
                        gb1[j] += dj
                k, kd = self.lr / len(part), self.lr * self.decay
                for j in range(H):
                    vW1[j] = [mo * v - k * g - kd * w for v, g, w in zip(vW1[j], gW1[j], W1[j])]
                    W1[j] = [w + v for w, v in zip(W1[j], vW1[j])]
                    vb1[j] = mo * vb1[j] - k * gb1[j]
                    b1[j] += vb1[j]
                vW2 = [mo * v - k * g - kd * w for v, g, w in zip(vW2, gW2, W2)]
                W2 = [w + v for w, v in zip(W2, vW2)]
                vb2 = mo * vb2 - k * gb2
                b2 += vb2
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        return self

    def proba(self, r):
        x = self.prep.vector(r)
        h = [math.tanh(b + dot(row, x)) for row, b in zip(self.W1, self.b1)]
        return sigmoid(self.b2 + dot(self.W2, h))


def models():
    return [ZeroR(), OneR(), Tree(), NaiveBayes(), KNN(15), Logistic(), NeuralNet()]


# ── Evaluation ──────────────────────────────────────────────────────────────
def stratified_folds(labels, k=10, seed=SEED):
    """Assign every record to one of k folds so each fold keeps the class proportions."""
    rng = random.Random(seed)
    fold, nxt = [0] * len(labels), 0
    for cls in (0, 1):
        idx = [i for i, y in enumerate(labels) if y == cls]
        rng.shuffle(idx)
        for i in idx:
            fold[i] = nxt % k
            nxt += 1
    return fold


def auc(ys, ps):
    """The probability that a random positive scores above a random negative (ties count half)."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    ranks = [0.0] * len(ps)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and ps[order[j + 1]] == ps[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n1 = sum(ys)
    n0 = len(ys) - n1
    return (sum(r for r, y in zip(ranks, ys) if y) - n1 * (n1 + 1) / 2) / (n1 * n0)


def counts(ys, ps, threshold=0.5):
    tp = sum(1 for y, p in zip(ys, ps) if y and p >= threshold)
    fp = sum(1 for y, p in zip(ys, ps) if not y and p >= threshold)
    return tp, fp, sum(ys) - tp, len(ys) - sum(ys) - fp          # tp, fp, fn, tn


def metrics(ys, ps, threshold=0.5):
    tp, fp, fn, tn = counts(ys, ps, threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0                # 0 when nothing is flagged
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / len(ys), "precision": precision, "recall": recall, "F1": f1,
            "AUC": auc(ys, ps)}


def cross_validate(ds, repeats=3, k=10):
    """Repeated stratified k-fold CV. Every model sees the same folds, and the preprocessing is
    refitted on each training set. Returns per-fold metrics and out-of-fold probabilities."""
    results, oof = {}, {}
    n = len(ds.labels)
    for rep in range(repeats):
        fold = stratified_folds(ds.labels, k, seed=SEED + rep)
        probs = {}
        for f in range(k):
            train = [i for i in range(n) if fold[i] != f]
            test = [i for i in range(n) if fold[i] == f]
            recs, ys = [ds.records[i] for i in train], [ds.labels[i] for i in train]
            prep = Prep(ds, recs)
            truth = [ds.labels[i] for i in test]
            for m in models():
                m.fit(recs, ys, prep)
                ps = [m.proba(ds.records[i]) for i in test]
                results.setdefault(m.name, []).append(metrics(truth, ps))
                slot = probs.setdefault(m.name, [None] * n)
                for i, p in zip(test, ps):
                    slot[i] = p
        for name, slot in probs.items():
            oof.setdefault(name, []).append(slot)
    return results, oof


def best_by_auc(results):
    return max(results, key=lambda name: statistics.mean(r["AUC"] for r in results[name]))


# ── Sections ────────────────────────────────────────────────────────────────
def section_describe(ds):
    n, pos = len(ds.labels), sum(ds.labels)
    print(f"{ds.path}: {n} records, {len(ds.numeric)} numeric and {len(ds.nominal)} nominal attributes; "
          f"{ds.target} = {ds.positive} for {pos} ({pos / n:.1%})")
    if ds.dropped:
        print(f"   dropped as an identifier (a different value in almost every record): {', '.join(ds.dropped)}")
    print(f"   {'numeric':<16}{'missing':>8}{'min':>9}{'median':>9}{'max':>9}"
          f"{'mean, ' + ds.positive:>13}{'mean, other':>13}")
    for c in ds.numeric:
        vals = [r[c] for r in ds.records if r[c] is not None]
        m1 = statistics.mean(r[c] for r, y in zip(ds.records, ds.labels) if y and r[c] is not None)
        m0 = statistics.mean(r[c] for r, y in zip(ds.records, ds.labels) if not y and r[c] is not None)
        print(f"   {c:<16}{n - len(vals):>8}{min(vals):>9g}{statistics.median(vals):>9g}{max(vals):>9g}"
              f"{m1:>13.1f}{m0:>13.1f}")
    print(f"   {'nominal':<16}  each value: how many records, and the share with {ds.target} = {ds.positive}")
    for c in ds.nominal:
        parts = []
        for lv in ds.levels[c]:
            ys = [y for r, y in zip(ds.records, ds.labels) if r[c] == lv]
            parts.append(f"{lv} {len(ys)} ({sum(ys) / len(ys):.0%})")
        miss = sum(1 for r in ds.records if r[c] is None)
        print(f"   {c:<16}  " + ", ".join(parts) + (f"; {miss} missing" if miss else ""))
    pairs = []
    for a, b in itertools.combinations(ds.numeric, 2):
        both = [(r[a], r[b]) for r in ds.records if r[a] is not None and r[b] is not None]
        if len(both) > 2:
            pairs.append((abs(statistics.correlation(*zip(*both))), a, b))
    if pairs:
        r, a, b = max(pairs)
        print(f"   most correlated numeric pair: {a} and {b} (r = {r:.2f})")


def section_compare(ds, cv, repeats):
    results, _ = cv
    n_folds = len(next(iter(results.values())))
    times = "once" if repeats == 1 else f"{repeats} times"
    print(f"seven models, stratified 10-fold cross-validation run {times}: {n_folds} folds, "
          f"the same for every model")
    print("mean ± standard deviation over the folds; accuracy, precision, recall and F1 use threshold 0.5")
    print(f"   {'model':<28}" + "".join(f"{m:>15}" for m in METRICS))
    for name, rows in results.items():
        cells = [f"{statistics.mean(r[m] for r in rows):.3f} ± {statistics.stdev([r[m] for r in rows]):.3f}"
                 for m in METRICS]
        print(f"   {name:<28}" + "".join(f"{c:>15}" for c in cells))
    best = best_by_auc(results)
    print(f"\npaired comparison with the best mean AUC, {best}, fold by fold:")
    print(f"   {'model':<28}{'AUC difference':>16}   {'folds better':>12} / tied / worse")
    for name, rows in results.items():
        if name == best:
            continue
        diffs = [a["AUC"] - b["AUC"] for a, b in zip(rows, results[best])]
        better, worse = sum(d > 1e-12 for d in diffs), sum(d < -1e-12 for d in diffs)
        print(f"   {name:<28}{statistics.mean(diffs):>+8.3f} ± {statistics.stdev(diffs):.3f}"
              f"   {better:>12} / {len(diffs) - better - worse:>4} / {worse:>5}")
    print("   a model that loses on nearly every fold is worse; small differences with wins on both sides")
    print("   are noise from this sample, and then the simpler, more explainable model is the better choice")


def section_threshold(ds, cv, miss_cost=10, alarm_cost=1):
    results, oof = cv
    best = best_by_auc(results)
    ps, ys = oof[best][0], ds.labels
    print(f"choosing a screening threshold for {best} from its out-of-fold predictions")
    print(f"(first repetition: every record scored by a model that never saw it); a missed case is taken to cost")
    print(f"{miss_cost} times as much as a false alarm, which sends a healthy person for a follow-up test")
    print("   threshold   flagged   recall   precision   missed   false alarms     cost")
    rows = []
    for t in (0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05):
        tp, fp, fn, _ = counts(ys, ps, t)
        cost = miss_cost * fn + alarm_cost * fp
        rows.append((cost, -t, t))
        print(f"   {t:>9.2f}   {(tp + fp) / len(ys):>7.1%}   {tp / (tp + fn):>6.1%}   "
              f"{(tp / (tp + fp) if tp + fp else 0):>9.1%}   {fn:>6}   {fp:>12}   {cost:>6}")
    _, _, t = min(rows)
    print(f"   lowest cost at threshold {t:.2f}; for well-calibrated probabilities, theory puts it at "
          f"1 / (1 + {miss_cost}) = {alarm_cost / (alarm_cost + miss_cost):.2f}")
    print("   (choosing the threshold on these same predictions flatters it a little: confirm it on new data)")


def knn_all_k(ds, train, test, ks):
    """k-NN probabilities for every k in ks at once (one neighbour search per test record)."""
    prep = Prep(ds, [ds.records[i] for i in train])
    X = [prep.vector(ds.records[i]) for i in train]
    ys = [ds.labels[i] for i in train]
    out = {k: [] for k in ks}
    for i in test:
        v = prep.vector(ds.records[i])
        near = heapq.nsmallest(max(ks), ((sum((a - b) ** 2 for a, b in zip(v, x)), j) for j, x in enumerate(X)))
        hits = list(itertools.accumulate(ys[j] for _, j in near))
        for k in ks:
            out[k].append(hits[k - 1] / k)
    return out


def section_tune(ds, ks=(1, 5, 15, 31, 61), outer=10, inner=5):
    n = len(ds.labels)
    fold = stratified_folds(ds.labels, outer, seed=SEED)
    print(f"nested cross-validation for k-NN: an inner {inner}-fold CV inside each outer training set picks k")
    print(f"from {', '.join(map(str, ks))} by AUC; the outer {outer} folds measure the whole procedure")
    print("   outer fold   k chosen   outer AUC")
    nested, chosen, by_k = [], [], {k: [] for k in ks}
    for f in range(outer):
        train = [i for i in range(n) if fold[i] != f]
        test = [i for i in range(n) if fold[i] == f]
        sub = stratified_folds([ds.labels[i] for i in train], inner, seed=SEED + 100 + f)
        scores = {k: [] for k in ks}
        for g in range(inner):
            itrain = [train[j] for j in range(len(train)) if sub[j] != g]
            itest = [train[j] for j in range(len(train)) if sub[j] == g]
            probs = knn_all_k(ds, itrain, itest, ks)
            for k in ks:
                scores[k].append(auc([ds.labels[i] for i in itest], probs[k]))
        k_best = max(ks, key=lambda k: (statistics.mean(scores[k]), -k))
        probs = knn_all_k(ds, train, test, ks)
        truth = [ds.labels[i] for i in test]
        for k in ks:
            by_k[k].append(auc(truth, probs[k]))
        chosen.append(k_best)
        nested.append(by_k[k_best][-1])
        print(f"   {f + 1:>10}   {k_best:>8}   {nested[-1]:>9.3f}")
    print(f"   nested estimate (k chosen inside each training set): mean AUC {statistics.mean(nested):.3f}")
    print("   every k scored on the same outer folds: " +
          ", ".join(f"k = {k} {statistics.mean(v):.3f}" for k, v in by_k.items()))
    k_peek = max(ks, key=lambda k: statistics.mean(by_k[k]))
    gap = statistics.mean(by_k[k_peek]) - statistics.mean(nested)
    print(f"   choosing k = {k_peek} because it scored best on those folds, and reporting {statistics.mean(by_k[k_peek]):.3f},")
    print(f"   would let the test folds help pick the model: an optimism of {gap:+.3f} here, and more with more candidates")


def section_explain(ds):
    prep = Prep(ds, ds.records)
    lr = Logistic().fit(ds.records, ds.labels, prep)
    names = prep.names()
    print(f"logistic regression fitted to all {len(ds.labels)} records "
          f"(ridge 1, numeric inputs standardized), strongest effects first:")
    print(f"   {'attribute':<26}{'weight':>8}{'odds ratio':>12}   for")
    for j in sorted(range(len(names)), key=lambda j: -abs(lr.w[j + 1])):
        name, w = names[j], lr.w[j + 1]
        if j < len(ds.numeric):
            per = f"one standard deviation ({prep.sd[name]:.1f})"
        else:
            c = name.split(" = ")[0]
            per = f"against {c} = {ds.levels[c][0]}"
        print(f"   {name:<26}{w:>+8.2f}{math.exp(w):>12.2f}   {per}")
    tree = Tree().fit(ds.records, ds.labels, prep)
    print(f"\nthe decision tree fitted to all {len(ds.labels)} records (depth ≤ {tree.max_depth}, "
          f"at least {tree.min_leaf} per leaf); p = P({ds.target} = {ds.positive}) in each leaf")
    for line in tree.show():
        print(line)


def selftest():
    labels = [1] * 30 + [0] * 70
    fold = stratified_folds(labels, 10)
    sizes = [fold.count(f) for f in range(10)]
    pos = [sum(1 for i, f in enumerate(fold) if f == g and labels[i]) for g in range(10)]
    print(f"stratified folds for 30 positives and 70 negatives: sizes {sizes}, positives {pos}")
    assert sizes == [10] * 10 and pos == [3] * 10
    m = metrics([1] * 50 + [0] * 150, [0.9] * 30 + [0.1] * 20 + [0.9] * 10 + [0.1] * 140)
    print("metrics for TP 30, FN 20, FP 10, TN 140: " +
          ", ".join(f"{k} {m[k]:.3f}" for k in ("accuracy", "precision", "recall", "F1")))
    assert [round(m[k], 3) for k in ("accuracy", "precision", "recall", "F1")] == [0.85, 0.75, 0.6, 0.667]
    a = auc([1, 1, 0, 1, 0, 0], [0.9, 0.8, 0.7, 0.6, 0.55, 0.4])
    print(f"AUC of a six-record ranking: {a:.3f} (8 of the 9 positive–negative pairs in the right order)")
    assert abs(a - 8 / 9) < 1e-12 and auc([1, 0, 1, 0], [0.5] * 4) == 0.5
    rng = random.Random(1)
    X = [[1.0, rng.gauss(0, 1)] for _ in range(3000)]
    ys = [1 if rng.random() < sigmoid(0.5 + 1.2 * x[1]) else 0 for x in X]
    w = irls(X, ys, ridge=0.0)
    print(f"IRLS on 3,000 records drawn from log-odds 0.5 + 1.2x: w = ({w[0]:.2f}, {w[1]:.2f})")
    assert abs(w[0] - 0.5) < 0.15 and abs(w[1] - 1.2) < 0.15
    ds = Dataset("screening.csv", "diabetes")
    assert ds.positive == "yes" and ds.dropped == ["patient"]
    prep = Prep(ds, ds.records[:100])
    gap = next(r for r in ds.records if r["blood_pressure"] is None)
    med = statistics.median(r["blood_pressure"] for r in ds.records[:100] if r["blood_pressure"] is not None)
    assert prep.fill(gap)["blood_pressure"] == med
    print(f"a missing blood pressure is filled with the training records' median ({med:g}), not the whole file's")
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description="A fair comparison of seven classifiers (standard library only).")
    ap.add_argument("command", choices=["describe", "compare", "threshold", "tune", "explain", "demo", "selftest"])
    ap.add_argument("--data", default="screening.csv")
    ap.add_argument("--target", default="diabetes")
    ap.add_argument("--positive", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return
    ds = Dataset(a.data, a.target, a.positive)
    cache = []

    def cv():
        if not cache:
            cache.append(cross_validate(ds, a.repeats))
        return cache[0]

    sections = {"describe": ("The data", lambda: section_describe(ds)),
                "compare": ("Seven models, one protocol", lambda: section_compare(ds, cv(), a.repeats)),
                "threshold": ("A threshold for screening", lambda: section_threshold(ds, cv())),
                "tune": ("Tuning without peeking", lambda: section_tune(ds)),
                "explain": ("What the models learned", lambda: section_explain(ds))}
    if a.command in sections:
        sections[a.command][1]()
        return
    for i, (title, fn) in enumerate(sections.values()):
        print(("\n" if i else "") + f"== {title} ==")
        fn()


if __name__ == "__main__":
    main()
