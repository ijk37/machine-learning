#!/usr/bin/env python3
"""
make_data.py: generate machines.csv, synthetic sensor readings from factory machines.

Every reading is invented (seed 37). Each machine is labeled fault or normal.
The fault region is nonlinear, so a straight boundary can't separate it:

  * strong vibration (over 1.0 mm/s) on a warm machine means a fault
  * a hot machine (over 75 °C) with moderate vibration means a fault
  * a small pocket of cold-start faults: 30–40 °C with 0.6–0.9 mm/s
  * about 7% of labels are flipped, as real inspection records are imperfect

Temperature (20–95) and vibration (0–1.5) are on very different scales, and
humidity is recorded but has nothing to do with faults.

Run:  python make_data.py
"""
import csv
import random

SEED = 37
N = 500


def is_fault(temp, vib):
    if vib > 1.0 and temp > 40:
        return True
    if temp > 75 and vib > 0.5:
        return True
    return 30 <= temp <= 40 and 0.6 <= vib <= 0.9


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, N + 1):
        temp = round(rng.uniform(20, 95), 1)
        vib = round(rng.uniform(0.0, 1.5), 3)
        hum = round(rng.uniform(30, 70), 1)
        fault = is_fault(temp, vib)
        if rng.random() < 0.07:
            fault = not fault
        rows.append({"machine": f"P{i:03d}", "temperature_c": temp, "vibration_mm_s": vib,
                     "humidity_pct": hum, "status": "fault" if fault else "normal"})
    with open("machines.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    faults = sum(r["status"] == "fault" for r in rows)
    print(f"wrote machines.csv: {N} machines, {faults} faults ({faults / N:.1%})")


if __name__ == "__main__":
    main()
