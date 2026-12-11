#!/usr/bin/env python3
"""
make_data.py: generate screening.csv, 500 invented patients from a diabetes-screening
program (seed 37). Nothing in it describes real people.

  patient          an identifier (P001 …): useless for prediction, and study.py drops it
  age              years, 25–75
  bmi              body-mass index
  waist_cm         waist circumference: closely tied to BMI, so it adds little new information
  glucose          fasting plasma glucose, mg/dL
  blood_pressure   systolic, mmHg; blank (missing) for about 5% of patients
  family_history   yes / no
  activity         low / moderate / high
  smoker           yes / no: generated with no effect on the outcome
  diabetes         yes / no: the class, drawn from a risk model in which glucose, BMI, age,
                   family history and activity matter, with a jump in risk at a fasting
                   glucose of 126 mg/dL

Run:  python make_data.py
"""
import csv
import math
import random

SEED = 37
N = 500


def main():
    rng = random.Random(SEED)
    rows = []
    for i in range(1, N + 1):
        age = rng.randint(25, 75)
        bmi = round(min(max(rng.gauss(28.5, 5.5), 17.0), 52.0), 1)
        waist = round(2.4 * bmi + 22 + rng.gauss(0, 5))
        glucose = round(rng.gauss(97 + 1.0 * (bmi - 28.5) + 0.3 * (age - 50), 15))
        bp = round(rng.gauss(122 + 0.45 * (age - 50) + 0.9 * (bmi - 28.5), 13))
        family = "yes" if rng.random() < 0.3 else "no"
        activity = rng.choices(["low", "moderate", "high"], weights=[40, 40, 20])[0]
        smoker = "yes" if rng.random() < 0.2 else "no"
        risk = (-1.0 + 0.07 * (glucose - 105) + 0.06 * (bmi - 28.5) + 0.035 * (age - 50)
                + 0.9 * (family == "yes") + 0.4 * (activity == "low") - 0.6 * (activity == "high")
                + 1.2 * (glucose >= 126))
        diabetes = "yes" if rng.random() < 1 / (1 + math.exp(-risk)) else "no"
        rows.append({"patient": f"P{i:03d}", "age": age, "bmi": bmi, "waist_cm": waist,
                     "glucose": glucose, "blood_pressure": "" if rng.random() < 0.05 else bp,
                     "family_history": family, "activity": activity, "smoker": smoker,
                     "diabetes": diabetes})
    with open("screening.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    pos = sum(r["diabetes"] == "yes" for r in rows)
    print(f"wrote screening.csv: {N} patients, {pos} with diabetes ({pos / N:.1%}), "
          f"{sum(r['blood_pressure'] == '' for r in rows)} missing a blood pressure")


if __name__ == "__main__":
    main()
