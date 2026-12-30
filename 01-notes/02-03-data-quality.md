# 02-03: Data Quality

Data is rarely collected for the analysis you want to run, and it's rarely clean. Sensors fail, people skip form fields, systems merge records twice, and somebody types an age of 250. Poor quality damages every later step: a model trained on garbage learns garbage, confidently. This lesson names the common problems and the standard ways to handle each one.

---

## What Goes Wrong

| Problem | What it looks like | Typical cause |
|---------|--------------------|---------------|
| **Noise** | Random distortion of true values | Measurement error, poor sensors, transmission errors |
| **Outliers** | Records very different from the rest | Rare but real events, or errors |
| **Missing values** | Blank, `NULL`, `?`, `N/A`, or a placeholder like `0` or `-999` | Field not collected, not applicable, sensor offline, respondent declined |
| **Duplicates** | The same entity recorded more than once | Merging sources; one person with two email addresses |
| **Wrong or fake data** | Values that are syntactically valid but false | Typos, default values, deliberate falsification, wrong units |
| **Inconsistency** | The same fact recorded different ways | `M`, `male`, `Male`; dates as `03/04/25` vs `2025-04-03` |

---

## Noise

**Noise** is the random component of a measurement: the part that isn't the signal. For objects, noise can be an extraneous object; for attributes, it's a modification of the original values.

```text
 true signal       ─╮  ╭─╮  ╭─╮  ╭─
                    ╰──╯ ╰──╯ ╰──╯
 signal + noise    ─╮╷╭╮╭─╮╷╭╮╷╭╮╷╭─      the shape is still there,
                    ╰┘╰┘ ╰┘╰┘╰┘╰┘╰┘       but each value is off
```

Examples: crackle on a bad phone line, static on an old TV, a scale that drifts by a few grams.

You can't remove noise from a single value (you don't know the true value), but you can **reduce its effect**: average repeated measurements, smooth over neighbors, aggregate ([03-01](03-01-aggregation-and-sampling.md)), or choose algorithms that are robust to it.

---

## Outliers: Problem or Prize?

**Outliers** are objects with characteristics considerably different from most of the data. Whether to remove them depends on the goal:

| Case | Treat outliers as | Example |
|------|-------------------|---------|
| **They interfere with the analysis** | Noise to detect and remove or down-weight | A thermometer reading of 900 °C in a weather dataset |
| **They are the goal of the analysis** | The signal you're looking for | Credit card fraud, network intrusion, a failing machine |

### Two simple detectors

```text
z-score rule:   z = (x − mean) / std        flag if |z| > 3
IQR rule:       IQR = Q3 − Q1               flag if x < Q1 − 1.5·IQR  or  x > Q3 + 1.5·IQR
```

**Worked example:** ages `21, 24, 25, 27, 29, 31, 33, 35, 38, 250`.

```text
Q1 = 25, Q3 = 35  →  IQR = 10
Fences: 25 − 15 = 10   and   35 + 15 = 50
250 > 50  →  outlier (almost certainly a typo for 25)
```

The IQR rule is more reliable here than the z-score, because the outlier itself inflates the mean and standard deviation that the z-score depends on.

> [!TIP]
> Before deleting an outlier, **look at it**. A typo should be corrected or removed; a real extreme value (a billionaire in an income survey) is real data, and dropping it changes what your model describes.

---

## Missing Values

### Why values go missing

- The information wasn't collected (a person declines to give their income).
- The attribute doesn't apply (annual income for a child).
- The recording failed (a sensor was offline).

### How to handle them

| Strategy | How | When it's reasonable | Risk |
|----------|-----|----------------------|------|
| **Eliminate objects** | Drop rows with missing values | Few rows affected, missing at random | Throws away data; bias if missingness isn't random |
| **Eliminate attributes** | Drop the column | Most of the column is missing | Lose a possibly useful attribute |
| **Estimate (impute)** | Replace with the mean or median (numeric) or the mode (categorical); or predict from other attributes | Moderate amounts missing | Shrinks the variance; can hide real patterns |
| **Ignore during analysis** | Skip the value in calculations that allow it | Algorithms that handle missing values natively (Naive Bayes, C4.5 trees) | None, if the algorithm supports it |
| **Flag it** | Add a "was missing" indicator attribute | Missingness itself may be informative | Adds a dimension |

**Worked example:** a blood-pressure column contains `72, 80, ?, 66, 0, 78`.

```text
Step 1: Is 0 a real value?  A diastolic blood pressure of 0 is impossible
        → treat 0 as missing too.  Values present: 72, 80, 66, 78
Step 2: Mean of present values = (72 + 80 + 66 + 78) / 4 = 74
        Median                 = (72 + 78) / 2          = 75
Step 3: Impute both gaps with the median (75), and add a flag column.
```

> [!WARNING]
> Placeholder zeros are the most common trap in real datasets. A model can't tell that "0 glucose" means "not measured", and will learn nonsense from it. Find and recode placeholders **before** anything else.

---

## Duplicates and Inconsistency

**Duplicate data** is a major issue when merging heterogeneous sources. The same customer appears twice with slightly different addresses, or once per email address. The process of finding and resolving these is called **data cleaning** (or deduplication, or entity resolution).

- **Exact duplicates:** identical rows; easy to drop.
- **Near duplicates:** "Jon Smith, 12 Oak St" vs. "John Smith, 12 Oak Street". Need fuzzy matching on names and normalized addresses.
- **Legitimate repeats:** two different people with the same name and birthday really exist. Don't merge blindly.

Inconsistent coding should be standardized before mining: one spelling per category, one date format, one unit per attribute.

---

## Measuring Quality: Precision, Bias, Accuracy

These terms describe the measurement process itself:

| Term | Meaning | Darts analogy |
|------|---------|---------------|
| **Precision** | Closeness of repeated measurements to each other | Darts tightly grouped |
| **Bias** | Systematic offset from the true value | The group is off-center |
| **Accuracy** | Closeness of measurements to the true value | Darts on the bullseye |

A scale that always reads 0.5 kg heavy is precise but biased. Averaging more readings fixes imprecision, but never bias.

---

## A Cleaning Checklist

```text
1. Profile every attribute: type, missing count, distinct values, min/max, distribution.
2. Recode placeholders (0, -999, "N/A", "?") as missing.
3. Standardize categories, units, and formats.
4. Find duplicates (exact, then near).
5. Examine outliers: correct typos, keep real extremes, decide per the goal.
6. Handle missing values (drop, impute, or flag) and record what you did.
7. Re-profile to confirm the fixes.
```

[Project 01](../04-projects/01-data-quality-profiler/README.md) builds a tool that does exactly this.

---

## Quick Reference

| Problem | First-line fix |
|---------|----------------|
| Noise | Average, smooth, aggregate; robust algorithms |
| Outliers (unwanted) | Detect with IQR or z-score; correct or remove |
| Outliers (the goal) | Keep; use anomaly detection |
| Missing values | Drop, impute (mean/median/mode), ignore, or flag |
| Duplicates | Exact match, then fuzzy match; resolve carefully |
| Inconsistency | Standardize codes, units, formats |

## Common Mistakes

- Treating placeholder zeros as real measurements.
- Removing every outlier automatically, including the fraud you were trying to find.
- Imputing the mean for a skewed attribute (income); the median is more representative.
- Imputing using statistics computed on the **whole** dataset, test set included. Compute them on the training data only (see [03-03](03-03-normalization-and-transformation.md)).
- Merging near-duplicates without checking; two different people can share a name.

---

> **Exercises:** [02 · Data & Data Quality exercises](../02-exercises/02-data-exe.md)
>
> **Quiz:** [Module 02 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=02)
>
> **Project:** [01 · Data Quality Profiler](../04-projects/01-data-quality-profiler/README.md)

---

⬅️ Previous: [02-02: Types of Data Sets](02-02-types-of-data-sets.md)  
➡️ Next: [03-01: Aggregation & Sampling](03-01-aggregation-and-sampling.md)
