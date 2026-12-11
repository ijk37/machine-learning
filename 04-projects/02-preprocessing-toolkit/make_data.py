#!/usr/bin/env python3
"""
make_data.py: generate members.csv, a synthetic gym-membership table.

Every record is invented. The data is clean (Project 01 handled cleaning);
what it has instead is the raw shape that preprocessing exists for:

  * attributes on wildly different scales (age in years, income in dollars)
  * a strongly right-skewed income with two extreme values
  * a nominal attribute (region) and an ordinal one (plan)
  * correlated attributes (age, tenure, income), useful for PCA
  * a minority class: about one member in four churned

Run:  python make_data.py        (rewrites members.csv; seed fixed at 37)
"""
import csv
import math
import random

SEED = 37
N = 400
REGIONS = ["North", "South", "East", "West", "Central"]
PLANS = ["Basic", "Plus", "Premium"]


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, N + 1):
        age = min(max(int(rng.gauss(38, 11)), 18), 75)
        months = max(1, int(rng.gauss(4 + 0.45 * (age - 18), 8)))
        income = round(math.exp(rng.gauss(10.75 + 0.012 * (age - 38), 0.42)), -2)
        plan = rng.choices(PLANS, weights=[5, 3, 2 + income / 40000])[0]
        distance = round(min(rng.expovariate(1 / 6.0), 40), 1)
        base = {"Basic": 3.5, "Plus": 5.0, "Premium": 7.0}[plan]
        visits = max(0, int(round(rng.gauss(base - 0.08 * distance, 2.2))))
        p = 0.58 if visits <= 2 else 0.22 if visits <= 5 else 0.05
        p += 0.12 if distance > 12 else 0.0
        p -= 0.10 if months > 24 else 0.0
        churned = "Yes" if rng.random() < max(0.01, p) else "No"
        rows.append({"member_id": f"M{i:04d}", "age": age, "income": int(income),
                     "months_member": months, "distance_km": distance,
                     "visits_per_month": visits, "plan": plan,
                     "region": rng.choice(REGIONS), "churned": churned})
    rows[57]["income"] = 410000          # two genuine but extreme incomes
    rows[311]["income"] = 690000
    with open("members.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    churn = sum(r["churned"] == "Yes" for r in rows)
    print(f"wrote members.csv: {len(rows)} rows, {churn} churned ({churn / len(rows):.1%})")


if __name__ == "__main__":
    main()
