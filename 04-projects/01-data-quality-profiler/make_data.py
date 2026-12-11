#!/usr/bin/env python3
"""
make_data.py: generate customers.csv, a deliberately messy synthetic dataset.

Every record is invented. The script plants the problems that real data
usually has, so profile.py has something to find:

  * blank cells (missing values) in income and region
  * placeholder zeros: age = 0 where the age was never recorded
  * outliers: a typo'd age of 250, and a few genuinely extreme incomes
  * a sentinel value: visits = 999 meaning "unknown", and plan = "?"
  * inconsistent codes: 'North', 'north', ' North ', 'N'
  * exact duplicate rows, and near-duplicates that differ only in formatting

Run:  python make_data.py        (rewrites customers.csv; seed fixed at 37)
"""
import csv
import random

SEED = 37
N = 300

REGIONS = ["North", "South", "East", "West"]
REGION_VARIANTS = {          # messy ways the same region gets typed
    "North": ["north", " North", "N", "NORTH"],
    "South": ["south", "S", "South "],
    "East": ["east", "E"],
    "West": ["west", "W", " west"],
}
PLANS = ["Basic", "Standard", "Premium"]
FIRST = ["Ava", "Ben", "Chloe", "Dev", "Ema", "Femi", "Gus", "Hana", "Ivan", "Jade",
         "Kofi", "Lena", "Mateo", "Nia", "Omar", "Pia", "Quinn", "Ravi", "Sara", "Tomas"]
LAST = ["Abara", "Brook", "Castillo", "Dunn", "Eriksen", "Fofana", "Garcia", "Hale",
        "Iqbal", "Jensen", "Kowal", "Lindqvist", "Mensah", "Novak", "Okafor", "Park"]


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, N + 1):
        age = int(rng.gauss(41, 12))
        age = min(max(age, 18), 85)
        income = round(rng.lognormvariate(10.9, 0.45), -2)      # median about $54k
        region = rng.choice(REGIONS)
        plan = rng.choices(PLANS, weights=[5, 3, 2])[0]
        visits = max(0, int(rng.gauss(6 if plan == "Premium" else 4, 2)))
        churn_p = 0.35 if visits <= 2 else 0.12
        churned = "Yes" if rng.random() < churn_p else "No"
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        rows.append({"customer_id": f"C{i:04d}", "name": name, "age": age,
                     "income": int(income), "region": region, "plan": plan,
                     "visits_per_month": visits, "churned": churned})

    # ── plant the problems ────────────────────────────────────────────────
    for r in rng.sample(rows, 24):                 # missing income (8%)
        r["income"] = ""
    for r in rng.sample(rows, 9):                  # missing region (3%)
        r["region"] = ""
    for r in rng.sample(rows, 7):                  # placeholder zeros for age
        r["age"] = 0
    rows[41]["age"] = 250                          # a typo for 25
    for idx in (17, 133, 260):                     # genuinely extreme incomes
        rows[idx]["income"] = rng.choice([480000, 615000, 1250000])
    for r in rng.sample(rows, 5):                  # sentinel 999 = unknown
        r["visits_per_month"] = 999
    for r in rng.sample(rows, 40):                 # inconsistent region codes
        if r["region"]:
            r["region"] = rng.choice(REGION_VARIANTS[r["region"]])
    for r in rng.sample(rows, 6):                  # inconsistent plan casing
        r["plan"] = r["plan"].lower()
    for r in rng.sample(rows, 4):                  # text placeholder for 'unknown'
        r["plan"] = "?"

    # exact duplicates (the same record exported twice)
    for idx in rng.sample(range(N), 4):
        rows.append(dict(rows[idx]))
    # near-duplicates: same customer, name typed differently
    for idx in rng.sample(range(N), 3):
        twin = dict(rows[idx])
        twin["name"] = "  " + twin["name"].upper()
        rows.append(twin)

    rng.shuffle(rows)
    with open("customers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote customers.csv: {len(rows)} rows")


if __name__ == "__main__":
    main()
