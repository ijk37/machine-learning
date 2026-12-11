#!/usr/bin/env python3
"""
rules.py: learn classification rules from categorical data.

Standard library only.

  python rules.py oner                 1R: the best set of single-attribute rules
  python rules.py covering             sequential covering with FOIL gain and RIPPER-style pruning
  python rules.py covering --no-prune  the same, without pruning
  python rules.py demo                 ZeroR, 1R and both rule sets, compared on a test set
  python rules.py selftest             check 1R and FOIL gain against the loan exercise

Options: --file tickets.csv --target escalated --positive yes
"""
import argparse
import csv
import math
import random
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37


# ── Data ────────────────────────────────────────────────────────────────────
def load(path, target):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    first = list(rows[0].keys())
    attrs = [a for a in first if a != target and len({r[a] for r in rows}) < len(rows) / 2]
    return rows, attrs


def split(rows, test_fraction=1 / 3, seed=SEED):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = round(len(rows) * (1 - test_fraction))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def values_of(rows, attr):
    return sorted({r[attr] for r in rows})


# ── Rules and decision lists ────────────────────────────────────────────────
def covers(conds, r):
    return all(r[a] == v for a, v in conds)


def rule_text(conds, cls, target):
    lhs = " ∧ ".join(f"{a} = {v}" for a, v in conds) if conds else "{ }"
    return f"({lhs}) → {target} = {cls}"


def classify(rules, default, r):
    for conds, cls in rules:
        if covers(conds, r):
            return cls
    return default


def evaluate(predict, rows, target, positive):
    tp = fp = fn = tn = 0
    for r in rows:
        guess, truth = predict(r), r[target]
        if guess == positive:
            tp, fp = (tp + 1, fp) if truth == positive else (tp, fp + 1)
        else:
            fn, tn = (fn + 1, tn) if truth == positive else (fn, tn + 1)
    acc = (tp + tn) / len(rows)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return acc, prec, rec, (tp, fp, fn, tn)


# ── ZeroR and 1R ────────────────────────────────────────────────────────────
def zero_r(rows, target):
    return Counter(r[target] for r in rows).most_common(1)[0][0]


def one_r(rows, attrs, target, verbose=True):
    majority = zero_r(rows, target)
    best = None
    if verbose:
        print("1R: one rule per value of each attribute; predict the value's majority class")
    for a in attrs:
        table = {}
        for v in values_of(rows, a):
            counts = Counter(r[target] for r in rows if r[a] == v)
            top = max(counts.values())
            winners = [c for c, n in counts.items() if n == top]
            table[v] = majority if majority in winners else sorted(winners)[0]
        errors = sum(1 for r in rows if r[target] != table[r[a]])
        if verbose:
            rule = ", ".join(f"{v}→{c}" for v, c in table.items())
            print(f"   {a:<15} errors {errors:>3}/{len(rows)}   {rule}")
        if best is None or errors < best[1]:
            best = (a, errors, table)
    if verbose:
        zero_errors = sum(1 for r in rows if r[target] != majority)
        print(f"   best attribute: {best[0]} ({best[1]} errors)")
        if best[1] == zero_errors:
            print(f"   every value of every attribute still has a {majority!r} majority, so 1R "
                  f"collapses to ZeroR")
    return best


# ── Sequential covering (RIPPER-style) ─────────────────────────────────────
def foil_gain(p0, n0, p1, n1):
    if p1 == 0:
        return -math.inf
    return p1 * (math.log2(p1 / (p1 + n1)) - math.log2(p0 / (p0 + n0)))


def grow_rule(grow, attrs, target, positive):
    """Learn-One-Rule: start from { } and add the condition with the best FOIL gain."""
    conds = []
    covered = grow
    while True:
        p0 = sum(1 for r in covered if r[target] == positive)
        n0 = len(covered) - p0
        if n0 == 0 or p0 == 0:
            break
        used = {a for a, _ in conds}
        best = None
        for a in attrs:
            if a in used:
                continue
            for v in values_of(covered, a):
                sub = [r for r in covered if r[a] == v]
                p1 = sum(1 for r in sub if r[target] == positive)
                gain = foil_gain(p0, n0, p1, len(sub) - p1)
                if best is None or gain > best[0]:
                    best = (gain, a, v)
        if best is None or best[0] <= 0:
            break
        conds.append((best[1], best[2]))
        covered = [r for r in covered if r[best[1]] == best[2]]
    return conds


def prune_value(conds, rows, target, positive):
    sub = [r for r in rows if covers(conds, r)]
    p = sum(1 for r in sub if r[target] == positive)
    n = len(sub) - p
    return (p - n) / (p + n) if p + n else -1.0


def prune_rule(conds, prune, target, positive):
    """Delete the final sequence of conditions that maximizes v = (p − n) / (p + n)."""
    best_k, best_v = len(conds), prune_value(conds, prune, target, positive)
    for k in range(len(conds) - 1, 0, -1):
        v = prune_value(conds[:k], prune, target, positive)
        if v >= best_v:                         # ties go to the shorter rule
            best_k, best_v = k, v
    return conds[:best_k]


def sequential_covering(train, attrs, target, positive, prune=True, verbose=True, seed=SEED):
    rng = random.Random(seed)
    rules, remaining = [], list(train)
    while any(r[target] == positive for r in remaining):
        if prune:
            shuffled = remaining[:]
            rng.shuffle(shuffled)
            cut = round(len(shuffled) * 2 / 3)
            grow, prune_set = shuffled[:cut], shuffled[cut:]
        else:
            grow, prune_set = remaining, None
        conds = grow_rule(grow, attrs, target, positive)
        grown = list(conds)
        if prune and conds:
            conds = prune_rule(conds, prune_set, target, positive)
        covered = [r for r in remaining if covers(conds, r)]
        p = sum(1 for r in covered if r[target] == positive)
        if not conds or p == 0 or p / len(covered) < 0.5:
            if verbose:
                print(f"   stop: the next rule would be wrong more often than right")
            break
        rules.append((conds, positive))
        if verbose:
            note = ""
            if len(conds) < len(grown):
                note = f"   (pruned from {len(grown)} conditions: dropped " + \
                       ", ".join(f"{a} = {v}" for a, v in grown[len(conds):]) + ")"
            print(f"   rule {len(rules)}: {rule_text(conds, positive, target)}   "
                  f"covers {len(covered)} remaining, {p} positive{note}")
        remaining = [r for r in remaining if not covers(conds, r)]
    default = zero_r(remaining, target) if remaining else zero_r(train, target)
    return rules, default


def describe_rules(rules, default, rows, target):
    width = max(len(rule_text(c, k, target)) for c, k in rules + [([], default)])
    print(f"   {'rule':<{width}} {'coverage':>8} {'accuracy':>9}")
    for conds, cls in rules + [([], default)]:
        sub = [r for r in rows if covers(conds, r)]
        acc = sum(1 for r in sub if r[target] == cls) / len(sub) if sub else 0.0
        print(f"   {rule_text(conds, cls, target):<{width}} {len(sub) / len(rows):>8.1%} {acc:>9.1%}")
    multi = sum(1 for r in rows if sum(covers(c, r) for c, _ in rules) > 1)
    none = sum(1 for r in rows if not any(covers(c, r) for c, _ in rules))
    print(f"   {multi} training records fire more than one rule (order decides); "
          f"{none} fire none (the default rule decides)")


# ── Commands ────────────────────────────────────────────────────────────────
def report(name, predict, test, target, positive, size):
    acc, prec, rec, (tp, fp, fn, tn) = evaluate(predict, test, target, positive)
    print(f"   {name:<28} {size:>5}  {acc:>8.1%}  {prec:>9.1%}  {rec:>7.1%}   TP {tp:>2} FP {fp:>2} FN {fn:>2} TN {tn:>3}")


def demo(path, target, positive):
    rows, attrs = load(path, target)
    train, test = split(rows)
    n_pos = sum(r[target] == positive for r in train)
    print(f"{path}: {len(rows)} records, attributes {', '.join(attrs)}")
    print(f"training {len(train)} ({n_pos} {target} = {positive}), test {len(test)}\n")

    base = zero_r(train, target)
    print(f"ZeroR: always predict {target} = {base}\n")
    a, _, table = one_r(train, attrs, target)
    print("\nsequential covering without pruning (rules for the minority class first):")
    raw_rules, raw_default = sequential_covering(train, attrs, target, positive, prune=False,
                                                 verbose=False)
    sizes = [len(c) for c, _ in raw_rules]
    tiny = sum(1 for c, _ in raw_rules if sum(covers(c, r) for r in train) <= 2)
    print(f"   learned {len(raw_rules)} rules with {sum(sizes) / len(sizes):.1f} conditions on average; "
          f"{tiny} of them cover 2 or fewer training records")
    for i, (c, k) in enumerate(raw_rules[:3], 1):
        print(f"   rule {i}: {rule_text(c, k, target)}")
    print(f"   ... and {len(raw_rules) - 3} more, ending with")
    print(f"   rule {len(raw_rules)}: {rule_text(*raw_rules[-1], target)}")
    print("\nsequential covering with RIPPER-style pruning (grow on 2/3, prune on 1/3):")
    rules, default = sequential_covering(train, attrs, target, positive, prune=True)
    print("\nthe pruned decision list on the training data:")
    describe_rules(rules, default, train, target)

    print(f"\ntest set ({len(test)} records), positive class {target} = {positive}:")
    print(f"   {'model':<28} {'rules':>5}  {'accuracy':>8}  {'precision':>9}  {'recall':>7}")
    report("ZeroR", lambda r: base, test, target, positive, 1)
    report(f"1R on {a}", lambda r: table.get(r[a], base), test, target, positive, len(table))
    report("covering, no pruning", lambda r: classify(raw_rules, raw_default, r), test, target,
           positive, len(raw_rules) + 1)
    report("covering, pruned", lambda r: classify(rules, default, r), test, target, positive,
           len(rules) + 1)


def selftest():
    cols = ["employment", "credit", "home", "default"]
    data = """Salaried Poor No Yes|Salaried Good Yes No|Self Fair No No|Salaried Fair Yes Yes
              Self Poor No No|Salaried Poor No Yes|Self Good No No|Self Poor Yes Yes
              Salaried Poor Yes Yes|Salaried Fair No No|Self Good Yes No|Salaried Good No No"""
    rows = [dict(zip(cols, rec.split())) for rec in data.replace("\n", "|").split("|")]
    errors = {}
    for a in cols[:3]:
        errors[a] = one_r(rows, [a], "default", verbose=False)[1]
    print(f"loan exercise, 1R errors: {errors}")
    assert errors == {"employment": 4, "credit": 2, "home": 4}
    g = foil_gain(5, 7, 4, 1)
    print(f"FOIL gain of credit = Poor for default = Yes: {g:.3f}")
    assert round(g, 3) == 3.764
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Rule learning (standard library only).")
    ap.add_argument("command", choices=["oner", "covering", "demo", "selftest"])
    ap.add_argument("--file", default="tickets.csv")
    ap.add_argument("--target", default="escalated")
    ap.add_argument("--positive", default="yes")
    ap.add_argument("--no-prune", action="store_true")
    args = ap.parse_args()
    if args.command == "selftest":
        selftest()
        return
    if args.command == "demo":
        demo(args.file, args.target, args.positive)
        return
    rows, attrs = load(args.file, args.target)
    train, test = split(rows)
    if args.command == "oner":
        a, _, table = one_r(train, attrs, args.target)
        acc, *_ = evaluate(lambda r: table.get(r[a]), test, args.target, args.positive)
        print(f"   test accuracy: {acc:.1%}")
    else:
        rules, default = sequential_covering(train, attrs, args.target, args.positive,
                                             prune=not args.no_prune)
        describe_rules(rules, default, train, args.target)
        acc, prec, rec, _ = evaluate(lambda r: classify(rules, default, r), test,
                                     args.target, args.positive)
        print(f"   test accuracy {acc:.1%}, precision {prec:.1%}, recall {rec:.1%}")


if __name__ == "__main__":
    main()
