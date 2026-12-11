#!/usr/bin/env python3
"""
tree.py: a decision tree classifier built from scratch (Hunt's algorithm).

Standard library only.

  python tree.py grow                    grow a full tree and print it
  python tree.py grow --max-depth 3      a shallow tree (pre-pruning)
  python tree.py depth                   training versus test accuracy by maximum depth
  python tree.py criteria                information gain, gain ratio and Gini compared
  python tree.py prune                   reduced-error and pessimistic post-pruning
  python tree.py idtrap                  what an ID attribute does to information gain
  python tree.py demo                    all of the above
  python tree.py selftest                check the impurity code against the loan exercise

Options: --criterion entropy|gini|ratio  --min-split N
"""
import argparse
import csv
import math
import random
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37
TARGET = "purchased"
ID = "session_id"


# ── Data ────────────────────────────────────────────────────────────────────
def load(path="sessions.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kinds = {}
    for a in rows[0]:
        if a == TARGET:
            continue
        try:
            for r in rows:
                float(r[a])
            kinds[a] = "num"
        except ValueError:
            kinds[a] = "cat"
    for r in rows:
        for a, k in kinds.items():
            if k == "num":
                r[a] = float(r[a])
    return rows, kinds


def split_three(rows, seed=SEED):
    """600 training rows (of which 200 also serve as a validation set) and 300 test rows."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    shuffled = [rows[i] for i in idx]
    n_test = len(rows) // 3
    test, train = shuffled[:n_test], shuffled[n_test:]
    n_val = len(train) // 3
    return train, train[n_val:], train[:n_val], test     # train, grow, validation, test


# ── Impurity ────────────────────────────────────────────────────────────────
def entropy(counts):
    n = sum(counts)
    return -sum(c / n * math.log2(c / n) for c in counts if c)


def gini(counts):
    n = sum(counts)
    return 1 - sum((c / n) ** 2 for c in counts)


def error(counts):
    return 1 - max(counts) / sum(counts)


def class_counts(rows):
    return Counter(r[TARGET] for r in rows)


def split_info(groups, n):
    return -sum(len(g) / n * math.log2(len(g) / n) for g in groups if g)


def score_split(parent, groups, criterion):
    """Higher is better for every criterion."""
    n = len(parent)
    if criterion == "gini":
        before = gini(list(class_counts(parent).values()))
        after = sum(len(g) / n * gini(list(class_counts(g).values())) for g in groups if g)
        return before - after
    before = entropy(list(class_counts(parent).values()))
    after = sum(len(g) / n * entropy(list(class_counts(g).values())) for g in groups if g)
    gain = before - after
    if criterion == "ratio":
        si = split_info(groups, n)
        return gain / si if si > 0 else 0.0
    return gain


# ── Finding the best split ──────────────────────────────────────────────────
def candidate_splits(rows, kinds):
    for a, kind in kinds.items():
        if kind == "cat":
            values = sorted({r[a] for r in rows})
            if len(values) > 1:
                yield a, None, values, [[r for r in rows if r[a] == v] for v in values]
        else:
            xs = sorted({r[a] for r in rows})
            for lo, hi in zip(xs, xs[1:]):
                t = (lo + hi) / 2
                yield a, t, None, [[r for r in rows if r[a] <= t], [r for r in rows if r[a] > t]]


def best_split(rows, kinds, criterion):
    best = None
    for a, t, values, groups in candidate_splits(rows, kinds):
        if sum(1 for g in groups if g) < 2:
            continue
        s = score_split(rows, groups, criterion)
        if best is None or s > best[0] + 1e-12:
            best = (s, a, t, values, groups)
    return best


# ── The tree ────────────────────────────────────────────────────────────────
class Node:
    def __init__(self, rows, depth):
        self.counts = class_counts(rows)
        self.n = len(rows)
        self.label = self.counts.most_common(1)[0][0]
        self.depth = depth
        self.attr = self.threshold = None
        self.children = {}                     # branch label → Node

    def is_leaf(self):
        return not self.children


def grow(rows, kinds, criterion="entropy", max_depth=None, min_split=2, min_gain=1e-9, depth=0):
    node = Node(rows, depth)
    if len(node.counts) == 1 or len(rows) < min_split or (max_depth is not None and depth >= max_depth):
        return node
    found = best_split(rows, kinds, criterion)
    if found is None or found[0] < min_gain:
        return node
    _, a, t, values, groups = found
    node.attr, node.threshold = a, t
    labels = values if t is None else ["≤", ">"]
    for lab, g in zip(labels, groups):
        if g:
            node.children[lab] = grow(g, kinds, criterion, max_depth, min_split, min_gain, depth + 1)
    return node


def predict(node, r):
    while not node.is_leaf():
        if node.threshold is None:
            child = node.children.get(r[node.attr])
        else:
            child = node.children.get("≤" if r[node.attr] <= node.threshold else ">")
        if child is None:                      # a value never seen at this node
            return node.label
        node = child
    return node.label


def accuracy(node, rows):
    return sum(1 for r in rows if predict(node, r) == r[TARGET]) / len(rows)


def leaves(node):
    return 1 if node.is_leaf() else sum(leaves(c) for c in node.children.values())


def depth(node):
    return 0 if node.is_leaf() else 1 + max(depth(c) for c in node.children.values())


def show(node, indent="   ", max_lines=40):
    lines = []

    def walk(n, prefix, branch):
        counts = ", ".join(f"{k} {v}" for k, v in sorted(n.counts.items()))
        if n.is_leaf():
            lines.append(f"{prefix}{branch}→ {n.label}  ({counts})")
            return
        lines.append(f"{prefix}{branch}[{n.attr}]  ({counts})")
        for lab, child in n.children.items():
            if n.threshold is None:
                text = f"= {lab}: "
            else:
                text = f"{lab} {n.threshold:g}: "
            walk(child, prefix + "   ", text)

    walk(node, indent, "")
    for line in lines[:max_lines]:
        print(line)
    if len(lines) > max_lines:
        print(f"{indent}... {len(lines) - max_lines} more lines")


# ── Post-pruning ────────────────────────────────────────────────────────────
def reduced_error_prune(node, validation):
    """Bottom-up: replace a subtree with a leaf if that doesn't raise validation errors."""
    if node.is_leaf():
        return node
    for lab, child in node.children.items():
        if node.threshold is None:
            part = [r for r in validation if r[node.attr] == lab]
        else:
            part = [r for r in validation if (r[node.attr] <= node.threshold) == (lab == "≤")]
        node.children[lab] = reduced_error_prune(child, part)
    subtree_errors = sum(1 for r in validation if predict(node, r) != r[TARGET])
    leaf_errors = sum(1 for r in validation if r[TARGET] != node.label)
    if leaf_errors <= subtree_errors:
        node.children = {}
    return node


def training_errors(node):
    if node.is_leaf():
        return node.n - node.counts[node.label]
    return sum(training_errors(c) for c in node.children.values())


def pessimistic_prune(node, omega=0.5):
    """C4.5-style: prune if (leaf errors + Ω) ≤ (subtree errors + Ω × leaves)."""
    if node.is_leaf():
        return node
    for lab in node.children:
        node.children[lab] = pessimistic_prune(node.children[lab], omega)
    as_leaf = node.n - node.counts[node.label] + omega
    as_tree = training_errors(node) + omega * leaves(node)
    if as_leaf <= as_tree:
        node.children = {}
    return node


# ── Experiments ─────────────────────────────────────────────────────────────
def section_grow(rows, kinds, criterion, max_depth, min_split):
    train, _, _, test = split_three(rows)
    kinds = {a: k for a, k in kinds.items() if a != ID}
    tree = grow(train, kinds, criterion, max_depth, min_split)
    limit = f", max depth {max_depth}" if max_depth is not None else ""
    print(f"tree grown on {len(train)} sessions ({criterion}{limit}, min split {min_split}): "
          f"{leaves(tree)} leaves, depth {depth(tree)}")
    print(f"   training accuracy {accuracy(tree, train):.1%}   test accuracy {accuracy(tree, test):.1%}")
    show(tree, max_lines=24 if max_depth is None else 40)


def section_depth(rows, kinds):
    train, _, _, test = split_three(rows)
    kinds = {a: k for a, k in kinds.items() if a != ID}
    print(f"maximum depth versus accuracy (entropy, trained on {len(train)}, tested on {len(test)}):")
    print("   depth  leaves   train    test   (#: test accuracy, from 70% to 95%)")
    best = None
    for d in list(range(1, 11)) + [None]:
        t = grow(train, kinds, "entropy", d)
        tr, te = accuracy(t, train), accuracy(t, test)
        bar = "#" * max(0, round((te - 0.70) * 200))
        label = "full" if d is None else f"{d:>4}"
        print(f"   {label:>5}  {leaves(t):>6}  {tr:6.1%}  {te:6.1%}   {bar}")
        if best is None or te > best[1]:
            best = (label.strip(), te)
    print(f"   best test accuracy at depth {best[0]}; past it, training accuracy keeps rising "
          f"while test accuracy falls")


def section_criteria(rows, kinds):
    train, _, _, test = split_three(rows)
    kinds = {a: k for a, k in kinds.items() if a != ID}
    print("splitting criterion (full trees, then trees limited to depth 4):")
    print("   criterion          root split                 leaves   test   | depth 4: leaves   test")
    for crit, name in (("entropy", "information gain"), ("ratio", "gain ratio"), ("gini", "Gini")):
        full = grow(train, kinds, crit)
        small = grow(train, kinds, crit, 4)
        root = f"{full.attr}" + (f" ≤ {full.threshold:g}" if full.threshold is not None else "")
        print(f"   {name:<18} {root:<26} {leaves(full):>6}  {accuracy(full, test):6.1%}   |"
              f"          {leaves(small):>3}  {accuracy(small, test):6.1%}")


def section_prune(rows, kinds):
    train, grow_set, validation, test = split_three(rows)
    kinds = {a: k for a, k in kinds.items() if a != ID}
    full = grow(train, kinds)
    print(f"post-pruning (full entropy tree on {len(train)} sessions):")
    print(f"   {'tree':<44} {'leaves':>6} {'test':>7}")
    print(f"   {'full tree':<44} {leaves(full):>6} {accuracy(full, test):>7.1%}")
    pruned = {}
    for omega in (0.5, 1.0, 2.0):
        pruned[omega] = pess = pessimistic_prune(grow(train, kinds), omega)
        label = f"pessimistic pruning (Ω = {omega:g}, all {len(train)} rows)"
        print(f"   {label:<44} {leaves(pess):>6} {accuracy(pess, test):>7.1%}")
    small = grow(grow_set, kinds)
    label = f"full tree on the {len(grow_set)} growing rows"
    print(f"   {label:<44} {leaves(small):>6} {accuracy(small, test):>7.1%}")
    rep = reduced_error_prune(grow(grow_set, kinds), validation)
    label = f"reduced-error pruning ({len(validation)} validation rows)"
    print(f"   {label:<44} {leaves(rep):>6} {accuracy(rep, test):>7.1%}")
    print("\nthe tree after pessimistic pruning with Ω = 1:")
    show(pruned[1.0])


def section_idtrap(rows, kinds):
    train, _, _, _ = split_three(rows)
    print(f"root split with {ID} included as an attribute ({len(train)} unique values):")
    for crit, name in (("entropy", "information gain"), ("ratio", "gain ratio")):
        scores = []
        for a, t, values, groups in candidate_splits(train, {k: v for k, v in kinds.items()}):
            if sum(1 for g in groups if g) >= 2:
                scores.append((score_split(train, groups, crit), a, t,
                               split_info(groups, len(train))))
        scores.sort(key=lambda s: -s[0])
        best = {}
        for s, a, t, si in scores:
            best.setdefault(a, (s, t, si))
        top = sorted(best.items(), key=lambda kv: -kv[1][0])[:3]
        print(f"   {name}: " + "; ".join(
            f"{a}{' ≤ ' + format(t, 'g') if t is not None else ''} {s:.3f} (split info {si:.2f})"
            for a, (s, t, si) in top))
    print(f"   information gain picks {ID}: one pure leaf per training session, useless on new data")


def selftest():
    cols = ["employment", "credit", "home", "income", TARGET]
    data = """Salaried Poor No 32 Yes|Salaried Good Yes 88 No|Self Fair No 44 No|Salaried Fair Yes 47 Yes|
              Self Poor No 51 No|Salaried Poor No 28 Yes|Self Good No 63 No|Self Poor Yes 41 Yes|
              Salaried Poor Yes 36 Yes|Salaried Fair No 58 No|Self Good Yes 95 No|Salaried Good No 72 No"""
    rows = []
    for i, rec in enumerate(data.replace("\n", "").split("|")):
        r = dict(zip(cols, rec.split()))
        r["income"] = float(r["income"])
        r["id"] = str(i)
        rows.append(r)
    c = list(class_counts(rows).values())
    print(f"loan exercise root: entropy {entropy(c):.3f}, Gini {gini(c):.3f}, error {error(c):.3f}")
    assert (round(entropy(c), 3), round(gini(c), 3), round(error(c), 3)) == (0.980, 0.486, 0.417)
    credit = [[r for r in rows if r["credit"] == v] for v in ("Good", "Fair", "Poor")]
    gain = score_split(rows, credit, "entropy")
    ratio = score_split(rows, credit, "ratio")
    print(f"credit: gain {gain:.4f}, split info {split_info(credit, 12):.3f}, gain ratio {ratio:.3f}")
    assert round(gain, 4) == 0.4495 and round(ratio, 3) == 0.289
    ids = [[r] for r in rows]
    print(f"record id: gain ratio {score_split(rows, ids, 'ratio'):.3f} (split info {split_info(ids, 12):.3f})")
    assert round(score_split(rows, ids, "ratio"), 3) == 0.273
    found = best_split(rows, {"income": "num"}, "entropy")
    left = found[4][0]
    g = 6 / 12 * gini(list(class_counts(left).values()))
    print(f"best income threshold: {found[2]:g} (gain {found[0]:.3f}, weighted Gini {g:.3f})")
    assert found[2] == 49 and round(found[0], 3) == 0.655
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Decision trees from scratch (standard library only).")
    ap.add_argument("command", choices=["grow", "depth", "criteria", "prune", "idtrap", "demo", "selftest"])
    ap.add_argument("--criterion", default="entropy", choices=["entropy", "gini", "ratio"])
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--min-split", type=int, default=2)
    ap.add_argument("--file", default="sessions.csv")
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return
    rows, kinds = load(a.file)
    if a.command == "grow":
        section_grow(rows, kinds, a.criterion, a.max_depth, a.min_split)
    elif a.command == "depth":
        section_depth(rows, kinds)
    elif a.command == "criteria":
        section_criteria(rows, kinds)
    elif a.command == "prune":
        section_prune(rows, kinds)
    elif a.command == "idtrap":
        section_idtrap(rows, kinds)
    else:
        for i, fn in enumerate((lambda: section_grow(rows, kinds, "entropy", 3, 2),
                                lambda: section_depth(rows, kinds),
                                lambda: section_criteria(rows, kinds),
                                lambda: section_prune(rows, kinds),
                                lambda: section_idtrap(rows, kinds))):
            if i:
                print()
            fn()


if __name__ == "__main__":
    main()
