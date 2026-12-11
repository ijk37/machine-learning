#!/usr/bin/env python3
"""
profile_data.py: profile a CSV file for data quality problems, then clean it.

Standard library only.

  python profile_data.py customers.csv            profile only
  python profile_data.py customers.csv --clean    profile, clean, and write output/

The profiler finds problems on its own (blanks, outliers, inconsistent codes,
duplicates). Deciding what is *impossible* (an age of 0, a visit count of 999)
needs domain knowledge, so those rules live in the RULES table below: edit it
for your own data.
"""
import argparse
import csv
import math
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8")

# Domain rules supplied by a person who knows the data. The profiler can flag
# suspicious values, but only these rules turn them into missing values.
RULES = {
    "age": {"min": 18, "max": 100, "zero_is_missing": True},
    "income": {"min": 0},
    "visits_per_month": {"min": 0, "max": 60, "sentinels": [999]},
}
PLACEHOLDERS = {"?", "n/a", "na", "null", "none", "-", "unknown"}   # text meaning 'missing'
ID_COLUMN = "customer_id"
IGNORE_FOR_DUPLICATES = {"name"}     # free text that may be typed differently


# ── Reading and typing ──────────────────────────────────────────────────────
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def as_number(text):
    try:
        return float(text)
    except ValueError:
        return None


def is_numeric_column(values):
    present = [v for v in values if v.strip() != ""]
    if not present:
        return False
    numeric = sum(1 for v in present if as_number(v) is not None)
    return numeric / len(present) >= 0.9


def quartiles(xs):
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[0], q[1], q[2]


# ── Profiling ───────────────────────────────────────────────────────────────
def profile_numeric(name, values):
    blanks = sum(1 for v in values if v.strip() == "")
    xs = [as_number(v) for v in values if v.strip() != ""]
    xs = [x for x in xs if x is not None]
    q1, med, q3 = quartiles(xs)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mean, sd = statistics.mean(xs), statistics.stdev(xs)
    iqr_out = sorted({x for x in xs if x < lo or x > hi})
    z_out = sorted({x for x in xs if sd and abs(x - mean) / sd > 3})
    zeros = sum(1 for x in xs if x == 0)
    common = Counter(xs).most_common(1)[0]
    print(f"\n[{name}]  numeric · {len(values)} values · {blanks} blank")
    print(f"   min {fmt(min(xs))}   Q1 {fmt(q1)}   median {fmt(med)}   Q3 {fmt(q3)}   max {fmt(max(xs))}")
    print(f"   mean {fmt(mean)}   sd {fmt(sd)}   IQR fences [{fmt(lo)}, {fmt(hi)}]")
    print(f"   IQR outliers ({len(iqr_out)} distinct): {preview(iqr_out)}")
    print(f"   |z| > 3      ({len(z_out)} distinct): {preview(z_out)}")
    if zeros:
        print(f"   zeros: {zeros}  ← real values, or placeholders for 'not recorded'?")
    rule = RULES.get(name, {})
    for s in rule.get("sentinels", []):
        n = sum(1 for x in xs if x == s)
        if n:
            print(f"   sentinel {fmt(s)} appears {n} times  ← a code for 'unknown', not a measurement")
    if common[1] > 0.2 * len(xs) and common[0] in (0, -1, 99, 999, 9999):
        print(f"   value {fmt(common[0])} is suspiciously common ({common[1]} times)")
    return {"blank": blanks, "iqr_out": iqr_out, "z_out": z_out}


def canonical_key(value):
    return value.strip().lower()


def profile_categorical(name, values):
    blanks = sum(1 for v in values if v.strip() == "")
    counts = Counter(v for v in values if v.strip() != "")
    groups = defaultdict(list)
    for v in counts:
        groups[canonical_key(v)].append(v)
    print(f"\n[{name}]  categorical · {len(values)} values · {blanks} blank · {len(counts)} distinct spellings")
    if len(groups) > 12:
        top = ", ".join(f"{v!r} ({n})" for v, n in counts.most_common(3))
        print(f"   high cardinality ({len(groups)} distinct values): free text or an identifier, not a category")
        print(f"   most common: {top}")
        return {"blank": blanks}
    for v, n in counts.most_common():
        print(f"   {v!r:<14} {n:>4}")
    variants = {k: vs for k, vs in groups.items() if len(vs) > 1}
    abbrevs = [v for v in counts if len(v.strip()) == 1 and v.strip().isalpha()]
    holders = [v for v in counts if canonical_key(v) in PLACEHOLDERS]
    if holders:
        print(f"   ⚠ placeholder text that means 'missing': "
              + ", ".join(f"{v!r} ×{counts[v]}" for v in holders))
    if variants:
        print(f"   ⚠ the same value spelled differently: "
              + "; ".join(" / ".join(repr(x) for x in vs) for vs in variants.values()))
    if abbrevs:
        print(f"   ⚠ one-letter codes, probably abbreviations: {', '.join(repr(a) for a in abbrevs)}")
    return {"blank": blanks}


def find_duplicates(fields, rows):
    exact = Counter(tuple(r[f] for f in fields) for r in rows)
    n_exact = sum(n - 1 for n in exact.values() if n > 1)
    keyed = Counter(
        tuple(canonical_key(r[f]) for f in fields if f not in IGNORE_FOR_DUPLICATES)
        for r in rows)
    n_near = sum(n - 1 for n in keyed.values() if n > 1) - n_exact
    ids = Counter(r[ID_COLUMN] for r in rows) if ID_COLUMN in fields else Counter()
    dup_ids = sorted(i for i, n in ids.items() if n > 1)
    print("\n[duplicates]")
    print(f"   exact duplicate rows: {n_exact}")
    print(f"   near-duplicates (identical once case and spacing are ignored, name excluded): {n_near}")
    if dup_ids:
        print(f"   {ID_COLUMN} values that appear more than once: {len(dup_ids)}  {preview(dup_ids)}")


# ── Cleaning ────────────────────────────────────────────────────────────────
def standardize_codes(rows, col):
    """Map spelling variants and one-letter abbreviations onto one canonical form."""
    counts = Counter(r[col] for r in rows if r[col].strip() != "")
    best = {}                                   # canonical key → most common spelling
    for v, n in counts.most_common():
        k = canonical_key(v)
        if len(k) > 1 and k not in best:
            best[k] = v.strip()
    changed = 0
    for r in rows:
        v = r[col]
        if v.strip() == "":
            continue
        k = canonical_key(v)
        target = best.get(k)
        if target is None and len(k) == 1:      # abbreviation: unique prefix match
            matches = [c for ck, c in best.items() if ck.startswith(k)]
            target = matches[0] if len(matches) == 1 else None
        if target and target != v:
            r[col] = target
            changed += 1
    return changed


def apply_rules(rows, col, rule):
    changed = 0
    for r in rows:
        x = as_number(r[col]) if r[col].strip() != "" else None
        if x is None:
            continue
        bad = (x in rule.get("sentinels", [])
               or (rule.get("zero_is_missing") and x == 0)
               or ("min" in rule and x < rule["min"])
               or ("max" in rule and x > rule["max"]))
        if bad:
            r[col] = ""
            changed += 1
    return changed


def clean(fields, rows, numeric_cols):
    log = []
    rows = [dict(r) for r in rows]
    trimmed = capitals = 0
    for r in rows:
        for col in fields:
            if col in numeric_cols:
                continue
            v = " ".join(r[col].split())          # trim and collapse stray spaces
            if v != r[col]:
                trimmed += 1
            if col == "name" and v.isupper():      # names typed in capitals
                v = v.title()
                capitals += 1
            r[col] = v
    log.append(f"text: trimmed stray spaces in {trimmed} cells; fixed {capitals} names typed in capitals")
    for col in fields:
        if col in numeric_cols:
            continue
        n = 0
        for r in rows:
            if canonical_key(r[col]) in PLACEHOLDERS:
                r[col] = ""
                n += 1
        if n:
            log.append(f"{col}: {n} placeholder values recoded as missing")
    for col in fields:
        if col not in numeric_cols and col not in (ID_COLUMN, "name"):
            n = standardize_codes(rows, col)
            if n:
                log.append(f"{col}: standardized {n} inconsistent codes")
    for col, rule in RULES.items():
        n = apply_rules(rows, col, rule)
        if n:
            log.append(f"{col}: {n} impossible or placeholder values recoded as missing")

    seen, kept = set(), []
    for r in rows:
        key = r[ID_COLUMN]
        if key in seen:
            continue
        seen.add(key)
        kept.append(r)
    log.append(f"duplicates: removed {len(rows) - len(kept)} repeated {ID_COLUMN} rows")
    rows = kept

    out_fields = list(fields)
    for col in fields:
        missing = [r for r in rows if r[col].strip() == ""]
        if not missing or col in (ID_COLUMN, "name"):
            continue
        if col in numeric_cols:
            fill = statistics.median(as_number(r[col]) for r in rows if r[col].strip() != "")
            fill_text = str(int(fill)) if float(fill).is_integer() else f"{fill:.2f}"
            how = f"median {fmt(fill)}"
        else:
            fill_text = Counter(r[col] for r in rows if r[col].strip() != "").most_common(1)[0][0]
            how = f"mode {fill_text!r}"
        flag = f"{col}_was_missing"
        out_fields.append(flag)
        for r in rows:
            r[flag] = "1" if r[col].strip() == "" else "0"
            if r[col].strip() == "":
                r[col] = fill_text
        log.append(f"{col}: imputed {len(missing)} missing values with the {how}; added {flag}")
    return out_fields, rows, log


def reprofile(fields, rows, numeric_cols):
    """Step 7 of the checklist: confirm the fixes with a quick second look."""
    print("\n== Re-profile of the cleaned data ==")
    for col in fields:
        if col in (ID_COLUMN, "name"):
            continue
        values = [r[col] for r in rows]
        blanks = sum(1 for v in values if v == "")
        if col in numeric_cols:
            xs = [as_number(v) for v in values if v != ""]
            print(f"   {col:<17} min {fmt(min(xs))}   median {fmt(statistics.median(xs))}"
                  f"   max {fmt(max(xs))}   blank {blanks}")
        else:
            counts = ", ".join(f"{v} {n}" for v, n in Counter(values).most_common())
            print(f"   {col:<17} {counts}")
    ids = [r[ID_COLUMN] for r in rows]
    print(f"   {ID_COLUMN:<17} {len(set(ids))} distinct of {len(ids)}")


# ── Helpers ─────────────────────────────────────────────────────────────────
def fmt(x):
    if isinstance(x, str):
        return x
    if float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:,.1f}"


def preview(items, k=6):
    items = list(items)
    shown = ", ".join(fmt(i) for i in items[:k])
    return shown + (" …" if len(items) > k else "") if items else "none"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("csvfile")
    ap.add_argument("--clean", action="store_true", help="write a cleaned copy to output/")
    args = ap.parse_args()

    fields, rows = read_csv(args.csvfile)
    print(f"== Profile of {args.csvfile}: {len(rows)} rows × {len(fields)} columns ==")
    numeric_cols = set()
    for col in fields:
        values = [r[col] for r in rows]
        if col == ID_COLUMN:
            print(f"\n[{col}]  identifier · {len(set(values))} distinct of {len(values)}")
            continue
        if is_numeric_column(values):
            numeric_cols.add(col)
            profile_numeric(col, values)
        else:
            profile_categorical(col, values)
    find_duplicates(fields, rows)

    if args.clean:
        out_fields, cleaned, log = clean(fields, rows, numeric_cols)
        os.makedirs("output", exist_ok=True)
        path = os.path.join("output", "customers_clean.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=out_fields)
            w.writeheader()
            w.writerows(cleaned)
        print("\n== Cleaning log ==")
        for line in log:
            print("   " + line)
        print(f"   wrote {path}: {len(cleaned)} rows × {len(out_fields)} columns")
        reprofile(fields, cleaned, numeric_cols)


if __name__ == "__main__":
    main()
