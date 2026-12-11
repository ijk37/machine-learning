#!/usr/bin/env python3
"""
make_data.py: generate sessions.csv, synthetic online-shop browsing sessions.

Every session is invented (seed 37). The class is whether the session ended
in a purchase. Purchases follow a few hidden rules, with noise, mixing numeric
and categorical attributes so the tree needs both kinds of split:

  * very short visits (under 2 minutes) almost never buy
  * returning visitors who view many pages usually buy
  * email-campaign visitors offered a big discount often buy
  * everything else buys now and then

Run:  python make_data.py
"""
import csv
import random

SEED = 37
N = 900


def purchase_probability(s):
    if s["minutes_on_site"] < 2:
        return 0.03
    if s["visitor"] == "returning" and s["pages_viewed"] > 8:
        return 0.78
    if s["traffic_source"] == "email" and s["discount_pct"] >= 15:
        return 0.72
    return 0.12


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, N + 1):
        visitor = rng.choices(["new", "returning"], [6, 4])[0]
        pages = max(1, int(rng.gauss(7 if visitor == "returning" else 5, 3.5)))
        s = {
            "session_id": f"S{i:04d}",
            "device": rng.choices(["mobile", "desktop", "tablet"], [5, 4, 1])[0],
            "visitor": visitor,
            "traffic_source": rng.choices(["search", "social", "email", "direct"], [4, 3, 2, 2])[0],
            "weekend": rng.choice(["yes", "no"]),
            "pages_viewed": pages,
            "minutes_on_site": round(max(0.2, rng.gauss(1.1 * pages, 2.5)), 1),
            "discount_pct": rng.choice([0, 0, 0, 5, 10, 15, 20, 25]),
        }
        s["purchased"] = "yes" if rng.random() < purchase_probability(s) else "no"
        rows.append(s)
    with open("sessions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    yes = sum(r["purchased"] == "yes" for r in rows)
    print(f"wrote sessions.csv: {N} sessions, {yes} purchases ({yes / N:.1%})")


if __name__ == "__main__":
    main()
