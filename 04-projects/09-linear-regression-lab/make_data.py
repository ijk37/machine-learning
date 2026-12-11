#!/usr/bin/env python3
"""
make_data.py: generate the two datasets for the linear regression lab (seed 37).

  apartments.csv  300 invented apartments: size, distance to the center, age,
                  floor, balcony, and monthly rent. Rent is linear in the
                  attributes plus noise, and two luxury penthouses are far
                  above the trend.
  energy.csv      220 invented days of a building's energy use against the
                  outdoor temperature: U-shaped (heating when cold, cooling
                  when hot), for the polynomial experiment. The first 120
                  days are a pool for drawing small training sets; the last
                  100 are test days.

Run:  python make_data.py
"""
import csv
import random

SEED = 37


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, 301):
        size = round(min(max(rng.gauss(70, 22), 25), 160))
        dist = round(rng.uniform(0.5, 15), 1)
        age = rng.randint(0, 80)
        floor = rng.randint(0, 12)
        balcony = 1 if rng.random() < 0.4 else 0
        rent = 400 + 14 * size - 35 * dist - 6 * age + 20 * floor + 120 * balcony + rng.gauss(0, 110)
        rows.append({"apartment": f"A{i:03d}", "size_m2": size, "distance_km": dist, "age_years": age,
                     "floor": floor, "balcony": balcony, "rent": round(rent)})
    rows[44]["rent"] += 2600                       # two luxury penthouses
    rows[45]["rent"] += 3100
    rows[44]["floor"] = rows[45]["floor"] = 12
    with open("apartments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    days = []
    for i in range(1, 221):
        temp = round(rng.uniform(-5, 38), 1)
        kwh = 30 + 0.09 * (temp - 18) ** 2 + rng.gauss(0, 6)
        days.append({"day": f"D{i:03d}", "temperature_c": temp, "energy_kwh": round(kwh, 1)})
    with open("energy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(days[0].keys()))
        w.writeheader()
        w.writerows(days)
    print("wrote apartments.csv (300 apartments) and energy.csv (220 days: 120 pool, 100 test)")


if __name__ == "__main__":
    main()
