# 02-01: Attributes & Measurement Scales

Every algorithm in this course makes assumptions about its input. Averaging zip codes, or computing the distance between "red" and "blue", produces numbers that mean nothing. To avoid that, you need to know what **type** each attribute is, which decides the operations you're allowed to perform on it. This lesson sets out the vocabulary of objects and attributes and the four measurement scales.

---

## Objects and Attributes

Most data you'll mine is a table:

```text
                 attributes (columns)
           ┌───────────┬──────────┬────────┬─────────┐
           │ Member ID │ Plan     │ Age    │ Churned │
           ├───────────┼──────────┼────────┼─────────┤
objects ─► │ 10041     │ Basic    │ 34     │ No      │
(rows)     │ 10042     │ Premium  │ 51     │ No      │
           │ 10043     │ Basic    │ 23     │ Yes     │
           └───────────┴──────────┴────────┴─────────┘
```

| Term | Meaning | Also called |
|------|---------|-------------|
| **Object** | One row: the thing being described | Record, instance, example, case, sample, point, entity |
| **Attribute** | One column: a property that varies across objects (or over time) | Feature, variable, field, characteristic, dimension |
| **Attribute value** | The number or symbol recorded for one object | |

### Attributes vs. attribute values

The attribute is the property; the value is how you happened to record it.

- **The same attribute can map to different values.** Height can be recorded as 1.75 m, 175 cm, or 5.74 ft. The property is the same.
- **Different attributes can map to the same values.** A member ID of 50 and an age of 50 are both the integer 50, but averaging ages is meaningful and averaging IDs is not.

A **measurement scale** is the rule that assigns values to an attribute. The scale, not the values, tells you what you can do with them.

---

## The Four Measurement Scales

| Scale | What the values tell you | Examples | Allowed operations |
|-------|--------------------------|----------|--------------------|
| **Nominal** | Only *which* category: values are names | Eye color, blood type, zip code, employee ID, country | `=`, `≠` → mode, counts, entropy, contingency tables, chi-square |
| **Ordinal** | Category **and order**, but gaps aren't equal | Letter grades, shirt size {S, M, L}, satisfaction 1–5, medal {bronze, silver, gold} | `<`, `>` → median, percentiles, rank correlation |
| **Interval** | Order **and meaningful differences**; zero is arbitrary | Temperature in °C or °F, calendar dates and years | `+`, `−` → mean, standard deviation, Pearson correlation, t-tests |
| **Ratio** | Differences **and meaningful ratios**; a true zero | Height, weight, age, counts, income, elapsed time, temperature in Kelvin | `×`, `÷` → everything above plus geometric mean, percent change |

Each scale has all the properties of the ones above it:

```text
             distinctness   order   differences   ratios
               (=, ≠)      (<, >)     (+, −)      (×, ÷)
 Nominal         ✔
 Ordinal         ✔           ✔
 Interval        ✔           ✔          ✔
 Ratio           ✔           ✔          ✔           ✔
```

Nominal and ordinal attributes are **categorical** (qualitative). Interval and ratio attributes are **numeric** (quantitative).

### The interval-vs-ratio test

Ask: **does "twice as much" make sense?**

- 20 °C is *not* "twice as hot" as 10 °C, because 0 °C is just the freezing point of water, not the absence of heat. Celsius is **interval**.
- 20 K *is* twice the thermal energy of 10 K, because 0 K (−273.15 °C) is absolute zero. Kelvin is **ratio**.
- A 4 kg bag is twice as heavy as a 2 kg bag. Weight is **ratio**.
- The year 2000 is not "twice" the year 1000. Calendar years are **interval**.

> [!TIP]
> Ratio attributes have a meaningful zero that means "none of it" (zero weight, zero dollars, zero elapsed time), and they can't be negative in their natural units.

---

## Discrete vs. Continuous

This is a separate question from the scale. It's about how many values are possible.

| | Discrete | Continuous |
|---|---|---|
| **Values** | Finite or countably infinite set | Any real number in a range |
| **Examples** | Zip codes, counts, number of children, words in a document | Temperature, height, weight, time |
| **Usually stored as** | Integers or symbols | Floating-point numbers |

**Binary** attributes are a special case of discrete attributes with exactly two values (yes/no, 0/1, true/false).

### Asymmetric binary attributes

Sometimes only the **presence** (a 1) carries information. In a supermarket, each product is a binary attribute "bought it or not". Two shoppers who both *didn't* buy one of 30,000 products aren't meaningfully similar. Attributes like that are **asymmetric binary**, and they need special similarity measures (the Jaccard coefficient, [04-02](04-02-similarity-measures.md)).

---

## Classifying Attributes in Practice

Some attributes can be read more than one way. Say which reading you're using and why.

| Attribute | Scale | Reasoning |
|-----------|-------|-----------|
| Shirt size (S, M, L, XL) | Ordinal | Ordered, but the gap S→M isn't the same "amount" as L→XL |
| Phone area code | Nominal | A number, but arithmetic on it is meaningless |
| Exam score out of 100 | Interval (often treated as ratio) | Is 0 "no knowledge"? Usually it isn't, so ratios are doubtful |
| Time of day on a 12-hour clock with AM/PM | Ordinal, or interval within one day | Order is clear; on a circular clock "difference" wraps around |
| Day of the week | Nominal or ordinal | Ordered in a week, but Sunday→Monday wraps, so it's cyclic |
| Number of siblings | Ratio, discrete | True zero; 4 siblings is twice as many as 2 |
| Pain rating 0–10 | Ordinal | People don't use equal steps |

> [!NOTE]
> Coding a category as a number doesn't change its scale. If "Basic = 1, Plus = 2, Premium = 3" is stored as integers, a model may still treat Premium as "three times" Basic. [03-02](03-02-discretization-and-encoding.md) shows how one-hot encoding avoids that.

---

## Why the Type Matters to Algorithms

| Algorithm needs... | Works directly with | Must transform first |
|--------------------|---------------------|----------------------|
| Distances (k-NN, clustering) | Interval and ratio, scaled | Nominal (one-hot), ordinal (map to ranks) |
| Counts per category (Naive Bayes, rules) | Nominal and ordinal | Continuous (discretize) or use a Gaussian model |
| Weighted sums (regression, neural nets) | Interval and ratio | Nominal (one-hot) |
| Comparisons `A < v` (decision trees) | Ordinal, interval, ratio | Nothing; nominal attributes use equality tests |

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Nominal | Names only: `=`, `≠` |
| Ordinal | Ordered categories: adds `<`, `>` |
| Interval | Meaningful differences, arbitrary zero: adds `+`, `−` |
| Ratio | True zero, meaningful ratios: adds `×`, `÷` |
| Discrete / continuous | Countable values / any real value in a range |
| Asymmetric binary | Only the 1s (presence) carry information |

## Common Mistakes

- Averaging nominal codes (mean zip code, mean product ID).
- Calling Celsius temperature "ratio" because the numbers can be divided. It has no true zero.
- Treating ordinal ratings as if the gaps were equal without saying so.
- Confusing the scale (nominal ... ratio) with discrete vs. continuous; they're independent questions.
- Treating presence/absence data as symmetric, so that shared absences inflate similarity.

---

> **Exercises:** [02 · Data & Data Quality exercises](../02-exercises/02-data-exe.md)
>
> **Quiz:** [Module 02 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=02)

---

⬅️ Previous: [01-03: The Data Mining Process & Ethics](01-03-process-and-ethics.md)  
➡️ Next: [02-02: Types of Data Sets](02-02-types-of-data-sets.md)
