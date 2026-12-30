# 02 · Exercises: Data & Data Quality

> **Notes reference:** [02-01](../01-notes/02-01-attributes-and-scales.md) · [02-02](../01-notes/02-02-types-of-data-sets.md) · [02-03](../01-notes/02-03-data-quality.md)
>
> **Quiz:** [Module 02 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=02)

---

## Q1: Measurement scales

Classify each attribute as nominal, ordinal, interval, or ratio. Where more than one reading is defensible, say why.

1. Hotel star rating (1–5 stars)
2. ISBN of a book
3. Temperature in degrees Fahrenheit
4. Package weight in kilograms
5. Agreement on a 5-point scale (strongly disagree … strongly agree)
6. Elevation relative to sea level, in meters
7. Number of children in a household
8. Blood type (A, B, AB, O)
9. Time taken to finish a marathon
10. Calendar year of birth

**Solution**

| # | Scale | Reasoning |
|---|-------|-----------|
| 1 | Ordinal | Ordered, but the gap from 1★ to 2★ isn't a fixed "amount" of quality |
| 2 | Nominal | An identifier; arithmetic on it is meaningless |
| 3 | Interval | Differences are meaningful; 0 °F isn't "no heat", so ratios aren't |
| 4 | Ratio | True zero; 4 kg is twice 2 kg |
| 5 | Ordinal | Ordered categories; equal gaps can't be assumed (often treated as interval, with care) |
| 6 | Interval | Sea level is an arbitrary zero (elevations can be negative); 200 m isn't "twice as high" in any absolute sense |
| 7 | Ratio (discrete) | True zero; counts can be compared by ratio |
| 8 | Nominal | Categories with no order |
| 9 | Ratio | Elapsed time has a true zero; a 4-hour run takes twice as long as a 2-hour run |
| 10 | Interval | Year 0 is a convention, so "twice the year" means nothing |

---

## Q2: Meaningful statistics

For each statistic, say whether it is meaningful and why.

1. The mean of employee ID numbers.
2. The median hotel star rating.
3. The mean temperature in °C over a week.
4. "Today (20 °C) is twice as warm as yesterday (10 °C)."
5. The mode of blood types in a sample.

**Solution**

```text
1. Not meaningful — IDs are nominal; only =, ≠ (mode, counts) apply.
2. Meaningful     — ordinal supports order statistics (median, percentiles).
3. Meaningful     — interval supports differences, so means and standard deviations work.
4. Not meaningful — Celsius has no true zero; in Kelvin the two days are 293.15 K and 283.15 K,
                    a ratio of only about 1.035.
5. Meaningful     — the mode works for every scale, including nominal.
```

---

## Q3: Types of data

For each dataset, name the data type and one property that affects how you'd mine it.

1. Ten thousand product reviews, each turned into word counts.
2. A log of who emailed whom inside a company.
3. A heart-rate monitor's reading every second for 24 hours.
4. Supermarket receipts.
5. A table of 500 patients with 12 lab measurements each.

**Solution**

| # | Type | Property that matters |
|---|------|-----------------------|
| 1 | Document data (term vectors) | High-dimensional and **sparse**; compare with cosine, not Euclidean |
| 2 | Graph data | The **links** carry the information (communities, central people) |
| 3 | Time series (ordered data) | **Autocorrelation**: test on later time periods, don't shuffle |
| 4 | Transaction data | Variable-length item sets; as binary data it's **asymmetric** |
| 5 | Record data (data matrix) | Dense numeric; **scale** attributes before distance-based methods |

---

## Q4: Finding outliers

Daily orders at a small shop over ten days: `12, 15, 14, 18, 16, 13, 17, 15, 45, 14`.

1. Use the IQR rule (Q1 and Q3 as medians of the lower and upper halves) to find any outliers.
2. Compute the z-score of 45 (use the population standard deviation). Does the |z| > 3 rule flag it?
3. Explain the difference.

**Solution**

```text
1. Sorted: 12 13 14 14 15 | 15 16 17 18 45
   Q1 = median(12,13,14,14,15) = 14     Q3 = median(15,16,17,18,45) = 17
   IQR = 3      fences: 14 − 4.5 = 9.5   and   17 + 4.5 = 21.5
   45 > 21.5  →  outlier

2. mean = 179/10 = 17.9
   σ = √[Σ(x − 17.9)² / 10] ≈ 9.19
   z(45) = (45 − 17.9) / 9.19 ≈ 2.95   →  |z| < 3, NOT flagged
```

3. The outlier inflates the mean (from about 14.9 without it to 17.9) and, much more, the standard deviation (from about 1.8 to 9.19). That **masks** it from the z-score rule. Quartiles are barely affected by one extreme value, so the IQR rule is more **robust**. Before removing the 45, check it: a large catering order is real data; a typo for 15 isn't.

---

## Q5: Placeholder zeros

A glucose column (mg/dL) contains: `89, 0, 137, 0, 116, 78, 0, 197, 125, 110`.

1. What's wrong with computing the mean directly?
2. Compute the mean and median of the real values.
3. Which would you impute, and what else would you add?

**Solution**

1. A glucose level of 0 is physiologically impossible: the zeros are **placeholders for missing values**. Averaging them in gives 852/10 = **85.2**, far too low, and teaches a model that "0" is a normal reading.

```text
2. Real values: 89, 137, 116, 78, 197, 125, 110   (n = 7)
   mean   = 852 / 7 ≈ 121.7
   sorted: 78 89 110 116 125 137 197  →  median = 116
```

3. The **median (116)**: the 197 pulls the mean up, and the median is robust to it. Also add a 0/1 **"glucose was missing"** column, because missingness may itself carry information (tests not ordered for low-risk patients, say). And compute the median on the **training** data only.

---

## Q6: Cleaning a table

Spot every data-quality problem in this extract:

| ID | Name | Sex | Age | City | Income ($) |
|----|------|-----|-----|------|------------|
| 101 | Ana Ruiz | F | 34 | Austin | 58,000 |
| 102 | B. Okafor | male | 290 | Dallas | 61,000 |
| 103 | Chen Li | M | 41 | | 75,000 |
| 104 | Ana Ruiz | Female | 34 | Austin | 58,000 |
| 105 | D. Novak | M | 29 | Houston | -1 |

**Solution**

| Problem | Where | Fix |
|---------|-------|-----|
| Inconsistent coding | Sex: `F`, `Female`, `M`, `male` | Standardize to one code per category |
| Impossible value (likely typo) | Age 290 (ID 102) | Check the source (29?); otherwise treat as missing |
| Missing value | City blank (ID 103) | Impute the mode, mark as unknown, or leave missing for methods that handle it |
| Probable duplicate | IDs 101 and 104: same name, age, city, income | Confirm and merge (a different ID suggests a second registration) |
| Placeholder | Income −1 (ID 105) | Recode as missing; impute the median and flag |

---

## Q7: Precision and bias

A lab's scale is tested by weighing a certified 100.0 g mass five times: `102.1, 102.0, 102.2, 101.9, 102.1`.

1. Is the scale precise? Is it biased? Is it accurate?
2. Will averaging more readings fix the problem?

**Solution**

```text
mean = 510.3 / 5 = 102.06 g      spread: 101.9 to 102.2 (within 0.3 g)
```

1. **Precise** (readings agree closely), **biased** (systematically about +2.06 g), therefore **not accurate**.
2. No. Averaging reduces random error (imprecision) but leaves a systematic offset untouched. The fix is **calibration**: subtract the bias, or adjust the instrument.

---

⬅️ Previous: [01 · Exercises: Foundations](01-foundations-exe.md)  
➡️ Next: [03 · Exercises: Data Preprocessing](03-preprocessing-exe.md)
