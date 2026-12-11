#!/usr/bin/env python3
"""
similarity.py: a nearest-neighbor search engine with interchangeable proximity measures.

Standard library only.

  python similarity.py tracks --query T01                 5 most similar tracks (z-scored, Euclidean)
  python similarity.py tracks --query T01 --raw           the same search on unscaled numbers
  python similarity.py tracks --query T01 --measure manhattan
  python similarity.py evaluate                           which measure finds same-genre neighbors?
  python similarity.py baskets --query C02                Jaccard versus SMC on shopping baskets
  python similarity.py docs --query "screen flickers"     cosine versus Euclidean on reviews
  python similarity.py pattern                            correlation versus Euclidean
  python similarity.py demo                               all of the above
  python similarity.py selftest                           check every measure against the notes
"""
import argparse
import csv
import math
import re
import statistics
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

FEATURES = ["tempo_bpm", "energy", "danceability", "acousticness", "duration_s"]


# ── Distance measures (smaller = more alike) ───────────────────────────────
def minkowski(x, y, r):
    return sum(abs(a - b) ** r for a, b in zip(x, y)) ** (1 / r)


def manhattan(x, y):
    return sum(abs(a - b) for a, b in zip(x, y))


def euclidean(x, y):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(x, y)))


def supremum(x, y):
    return max(abs(a - b) for a, b in zip(x, y))


# ── Similarity measures (larger = more alike) ──────────────────────────────
def smc(x, y):
    """Simple matching coefficient for two 0/1 vectors."""
    return sum(1 for a, b in zip(x, y) if a == b) / len(x)


def jaccard_sets(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def jaccard(x, y):
    m11 = sum(1 for a, b in zip(x, y) if a == b == 1)
    m_any = sum(1 for a, b in zip(x, y) if a == 1 or b == 1)
    return m11 / m_any if m_any else 1.0


def cosine(x, y):
    dot = sum(a * b for a, b in zip(x, y))
    nx, ny = math.sqrt(sum(a * a for a in x)), math.sqrt(sum(b * b for b in y))
    return dot / (nx * ny) if nx and ny else 0.0


def correlation(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    return cosine([a - mx for a in x], [b - my for b in y])


def gower(a, b, kinds, ranges):
    """Gower similarity for mixed records. kinds: 'num', 'nom' or 'asym' per attribute."""
    total = count = 0.0
    for x, y, kind, rng in zip(a, b, kinds, ranges):
        if kind == "num":
            s = 1 - abs(x - y) / rng
        elif kind == "asym" and not x and not y:
            continue                               # shared absence: skip the attribute
        else:
            s = 1.0 if x == y else 0.0
        total += s
        count += 1
    return total / count


DISTANCES = {"euclidean": euclidean, "manhattan": manhattan, "supremum": supremum}


# ── Tracks: dense numeric data ──────────────────────────────────────────────
def load_tracks(path="tracks.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["vec"] = [float(r[c]) for c in FEATURES]
    return rows


def standardize(rows):
    cols = list(zip(*(r["vec"] for r in rows)))
    stats = [(statistics.mean(c), statistics.pstdev(c)) for c in cols]
    for r in rows:
        r["z"] = [(v - m) / s for v, (m, s) in zip(r["vec"], stats)]
    return stats


def neighbors(rows, query, measure, key, k=5):
    q = next(r for r in rows if r["track_id"] == query)
    if measure == "cosine":
        scored = [(1 - cosine(q[key], r[key]), r) for r in rows if r is not q]
    else:
        scored = [(DISTANCES[measure](q[key], r[key]), r) for r in rows if r is not q]
    return q, sorted(scored, key=lambda t: t[0])[:k]


def show_track(r, prefix="   "):
    v = r["vec"]
    return (f"{prefix}{r['track_id']}  {r['title']:<18} {r['genre']:<8} tempo {v[0]:>3.0f}  "
            f"energy {v[1]:.2f}  dance {v[2]:.2f}  acoustic {v[3]:.2f}  {v[4]:>3.0f}s")


def section_tracks(query="T01", measure="euclidean", raw=False, rows=None):
    rows = rows or load_tracks()
    standardize(rows)
    key = "vec" if raw else "z"
    q, best = neighbors(rows, query, measure, key)
    scale = "raw numbers" if raw else "z-scores"
    print(f"query:{show_track(q, ' ')[0:]}")
    print(f"5 nearest by {measure} on {scale}:")
    for d, r in best:
        mark = "✓" if r["genre"] == q["genre"] else " "
        print(f"{show_track(r)}   d={d:.3f} {mark}")
    same = sum(1 for _, r in best if r["genre"] == q["genre"])
    print(f"   same genre as the query: {same} of 5")


def precision_at_k(rows, measure, key, k=5):
    hits = 0
    for q in rows:
        _, best = neighbors(rows, q["track_id"], measure, key, k)
        hits += sum(1 for _, r in best if r["genre"] == q["genre"])
    return hits / (k * len(rows))


def section_evaluate(rows=None):
    rows = rows or load_tracks()
    standardize(rows)
    print("every track as a query: what share of its 5 nearest neighbors share its genre?")
    print("   (genre is never used by the measures; chance level is 6 of 41 = 0.146)")
    print(f"   {'measure':<11} {'raw numbers':>12} {'z-scores':>10}")
    for m in ("euclidean", "manhattan", "supremum", "cosine"):
        print(f"   {m:<11} {precision_at_k(rows, m, 'vec'):>12.3f} {precision_at_k(rows, m, 'z'):>10.3f}")
    spread = {c: statistics.pstdev([r["vec"][i] for r in rows]) for i, c in enumerate(FEATURES)}
    print("   standard deviation of each raw feature: "
          + ", ".join(f"{c} {s:.2f}" for c, s in spread.items()))


# ── Baskets: asymmetric binary data ────────────────────────────────────────
def load_baskets(path="baskets.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["set"] = set(r["items"].split(";"))
    catalog = sorted(set().union(*(r["set"] for r in rows)))
    for r in rows:
        r["bits"] = [1 if p in r["set"] else 0 for p in catalog]
    return rows, catalog


def section_baskets(query="C02"):
    rows, catalog = load_baskets()
    q = next(r for r in rows if r["customer"] == query)
    print(f"query {q['customer']} ({q['shopper_type']}, {len(q['set'])}-item basket): {', '.join(sorted(q['set']))}")
    print(f"catalog: {len(catalog)} products, so most positions are shared zeros")
    for name, fn in (("SMC", smc), ("Jaccard", jaccard)):
        scored = sorted(((fn(q["bits"], r["bits"]), r) for r in rows if r is not q),
                        key=lambda t: -t[0])[:3]
        print(f"top 3 by {name}:")
        for s, r in scored:
            shared = len(q["set"] & r["set"])
            print(f"   {r['customer']}  {r['shopper_type']:<10} {len(r['set']):>2}-item basket, "
                  f"{shared} shared   {name} = {s:.3f}")
    light = [r for r in rows if r["shopper_type"] == "light"]
    avg_smc = statistics.mean(smc(q["bits"], r["bits"]) for r in light)
    avg_j = statistics.mean(jaccard(q["bits"], r["bits"]) for r in light)
    print(f"average similarity to the {len(light)} light shoppers (1–2 items): "
          f"SMC {avg_smc:.3f}, Jaccard {avg_j:.3f}")
    regular = [r for r in rows if r["shopper_type"] != "light"]
    print(f"every regular shopper as a query ({len(regular)}): share of the top 3 with the same shopper type")
    for name, fn in (("SMC", smc), ("Jaccard", jaccard), ("cosine", cosine)):
        hits = 0
        for qq in regular:
            top = sorted(((fn(qq["bits"], r["bits"]), r) for r in rows if r is not qq),
                         key=lambda t: -t[0])[:3]
            hits += sum(1 for _, r in top if r["shopper_type"] == qq["shopper_type"])
        print(f"   {name:<8} {hits / (3 * len(regular)):.3f}")


# ── Reviews: documents as term-count vectors ───────────────────────────────
STOPWORDS = {"the", "and", "is", "a", "was", "with", "my", "for", "at", "after", "even",
             "about", "will", "not", "of", "to", "in", "it"}


def tokens(text):
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS]


def load_reviews(path="reviews.txt"):
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t", 1)) for line in f if line.strip()]


def section_docs(query="my battery drains quickly"):
    docs = load_reviews()
    vocab = sorted({w for _, text in docs for w in tokens(text)} | set(tokens(query)))
    vec = lambda text: [Counter(tokens(text))[w] for w in vocab]
    qv = vec(query)
    print(f"query: \"{query}\"  →  terms {tokens(query)}")
    print(f"vocabulary: {len(vocab)} terms after removing stopwords")
    for name in ("cosine", "euclidean"):
        if name == "cosine":
            scored = sorted(((cosine(qv, vec(t)), i, t) for i, t in docs), key=lambda s: -s[0])
        else:
            scored = sorted(((euclidean(qv, vec(t)), i, t) for i, t in docs), key=lambda s: s[0])
        print(f"top 3 by {name}:")
        for s, i, t in scored[:3]:
            print(f"   {i}  {s:.3f}  {t[:62]}{'…' if len(t) > 62 else ''}")
    d1 = dict(docs)["R01"]
    d2 = dict(docs)["R18"]
    print(f"R18 is R01 written twice: cosine(R01, R18) = {cosine(vec(d1), vec(d2)):.3f}, "
          f"Euclidean = {euclidean(vec(d1), vec(d2)):.3f}")


# ── Pattern versus magnitude ────────────────────────────────────────────────
def section_pattern():
    months = "Jan Feb Mar Apr May Jun".split()
    a = [100, 120, 140, 160, 180, 200]
    b = [10 * x for x in a]
    c = [160, 140, 170, 150, 160, 140]
    print("monthly spending ($):  " + "  ".join(f"{m:>5}" for m in months))
    for name, v in (("A", a), ("B = 10 × A", b), ("C", c)):
        print(f"   {name:<12}        " + "  ".join(f"{x:>5}" for x in v))
    print(f"   Euclidean(A, B) = {euclidean(a, b):,.1f}   correlation(A, B) = {correlation(a, b):+.3f}")
    print(f"   Euclidean(A, C) = {euclidean(a, c):,.1f}     correlation(A, C) = {correlation(a, c):+.3f}")
    print("   Euclidean: A is like C (similar amounts).  Correlation: A is like B (the same trend).")


def selftest():
    p, q = (1, 4, 2, 6), (3, 1, 2, 2)
    got = (manhattan(p, q), euclidean(p, q), minkowski(p, q, 3), supremum(p, q))
    print("L1 {:.0f}  L2 {:.3f}  L3 {:.3f}  L∞ {:.0f}".format(*got))
    assert [round(g, 3) for g in got] == [9, 5.385, 4.626, 4]
    x = [1, 0, 1, 0, 0, 1, 0, 0, 0, 1]
    y = [1, 0, 0, 0, 0, 1, 1, 0, 0, 0]
    print(f"SMC {smc(x, y):.2f}  Jaccard {jaccard(x, y):.2f}  "
          f"sets {jaccard_sets({'coffee', 'milk', 'sugar'}, {'coffee', 'milk', 'bread', 'jam'}):.2f}")
    assert (smc(x, y), jaccard(x, y)) == (0.7, 0.4)
    d1, d2 = (2, 0, 1, 3, 0, 1), (1, 1, 0, 2, 0, 0)
    print(f"cosine {cosine(d1, d2):.3f}  cosine(d1, 2·d1) {cosine(d1, [2 * v for v in d1]):.3f}  "
          f"Euclidean(d1, 2·d1) {euclidean(d1, [2 * v for v in d1]):.3f}")
    assert round(cosine(d1, d2), 3) == 0.843
    r = correlation([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
    print(f"correlation {r:.2f}")
    assert round(r, 2) == 0.77
    g = gower([30, 50, "Basic", 1], [45, 80, "Premium", 1], ["num", "num", "nom", "asym"], [50, 100, None, None])
    print(f"Gower {g:.2f}")
    assert round(g, 2) == 0.60
    print("selftest passed: every value matches the notes")


def main():
    ap = argparse.ArgumentParser(description="Similarity search (standard library only).")
    ap.add_argument("section", choices=["tracks", "evaluate", "baskets", "docs", "pattern", "demo", "selftest"])
    ap.add_argument("--query")
    ap.add_argument("--measure", default="euclidean", choices=["euclidean", "manhattan", "supremum", "cosine"])
    ap.add_argument("--raw", action="store_true", help="use unscaled numbers (tracks)")
    a = ap.parse_args()
    if a.section == "selftest":
        selftest()
    elif a.section == "tracks":
        section_tracks(a.query or "T01", a.measure, a.raw)
    elif a.section == "evaluate":
        section_evaluate()
    elif a.section == "baskets":
        section_baskets(a.query or "C05")
    elif a.section == "docs":
        section_docs(a.query) if a.query else section_docs()
    elif a.section == "pattern":
        section_pattern()
    else:
        print("== Tracks: the same query, unscaled and scaled ==")
        section_tracks("T01", "euclidean", raw=True)
        print()
        section_tracks("T01", "euclidean", raw=False)
        print("\n== Which measure works best? ==")
        section_evaluate()
        print("\n== Baskets: SMC versus Jaccard ==")
        section_baskets("C02")
        print("\n== Reviews: cosine versus Euclidean ==")
        section_docs()
        print("\n== Pattern versus magnitude ==")
        section_pattern()


if __name__ == "__main__":
    main()
