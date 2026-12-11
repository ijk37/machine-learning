#!/usr/bin/env python3
"""
make_data.py: generate tickets.csv, synthetic customer-support tickets.

Every ticket is invented (seed 37). The class is whether the ticket was
escalated to a senior engineer. Escalation follows a few hidden rules, with
noise, so a rule learner has something real (but imperfect) to discover:

  * high priority and a slow first response usually escalates
  * enterprise customers whose ticket was reopened usually escalate
  * hardware problems reported by phone escalate more often than not
  * anything else escalates only occasionally

Run:  python make_data.py
"""
import csv
import random

SEED = 37
N = 600
ATTRS = {
    "channel": (["email", "chat", "phone"], [5, 3, 2]),
    "priority": (["low", "medium", "high"], [4, 4, 2]),
    "product": (["app", "web", "hardware"], [4, 4, 2]),
    "tier": (["free", "pro", "enterprise"], [5, 3, 2]),
    "first_response": (["fast", "slow"], [6, 4]),
    "reopened": (["no", "yes"], [7, 3]),
}


def escalation_probability(t):
    if t["priority"] == "high" and t["first_response"] == "slow":
        return 0.85
    if t["tier"] == "enterprise" and t["reopened"] == "yes":
        return 0.80
    if t["product"] == "hardware" and t["channel"] == "phone":
        return 0.65
    return 0.06


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, N + 1):
        t = {"ticket": f"K{i:04d}"}
        for name, (values, weights) in ATTRS.items():
            t[name] = rng.choices(values, weights)[0]
        t["escalated"] = "yes" if rng.random() < escalation_probability(t) else "no"
        rows.append(t)
    with open("tickets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    yes = sum(r["escalated"] == "yes" for r in rows)
    print(f"wrote tickets.csv: {N} tickets, {yes} escalated ({yes / N:.1%})")


if __name__ == "__main__":
    main()
