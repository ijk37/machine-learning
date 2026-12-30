# 03-01: Aggregation & Sampling

**Preprocessing** turns raw data into a form an algorithm can use well. This module covers the standard toolkit: aggregation, sampling, discretization and binarization, attribute transformation, and dimensionality reduction. This lesson covers the two techniques that change *how much* data you work with: aggregation combines records, and sampling selects a subset of them.

---

## The Preprocessing Toolkit at a Glance

| Technique | What it does | Lesson |
|-----------|--------------|--------|
| **Aggregation** | Combine several records or attributes into one | this lesson |
| **Sampling** | Work with a representative subset | this lesson |
| **Discretization & binarization** | Turn continuous values into categories; categories into 0/1 columns | [03-02](03-02-discretization-and-encoding.md) |
| **Attribute transformation** | Rescale or reshape values (normalization, logs) | [03-03](03-03-normalization-and-transformation.md) |
| **Dimensionality reduction & feature selection** | Use fewer, better attributes | [03-04](03-04-dimensionality-and-feature-selection.md) |

---

## Aggregation

**Aggregation** combines two or more attributes (or objects) into a single attribute (or object).

```text
Daily sales (one row per store per day)           Monthly sales by region
store   region  date        sales                 region  month     total sales
S01     North   2025-03-01   412     ── sum ──►   North   2025-03   48,920
S01     North   2025-03-02   388                  South   2025-03   61,305
S02     South   2025-03-01   530                  ...
...
```

### Why aggregate?

| Purpose | Example |
|---------|---------|
| **Data reduction** | Millions of daily rows become thousands of monthly rows: less memory, faster algorithms |
| **Change of scale** | Cities → regions → countries; days → weeks → months → years |
| **More stable data** | Aggregated values vary less than the individual values they summarize |

The third point is subtle and important. Daily rainfall at one weather station jumps around wildly; the **average** monthly rainfall over a region is much smoother. In a study of rainfall over a large country, the standard deviation of *yearly* average precipitation per grid cell was far smaller than that of *monthly* averages. Aggregation averages out the noise.

### What you lose

Aggregation discards detail. Monthly totals can't tell you which weekday is busiest, and regional averages can hide a single failing store. Choose the level of aggregation to match the question.

| Aggregate with | When the attribute is |
|----------------|-----------------------|
| Sum | Additive quantities (sales, counts) |
| Mean, median | Levels (temperature, price) |
| Min, max | Extremes matter (peak load, lowest stock) |
| Mode, count | Categorical attributes |

---

## Sampling

**Sampling** means selecting a subset of the objects to analyze. Statisticians sample because obtaining the full population is expensive or impossible; data miners usually sample because **processing** the full dataset is too slow, or to build training and test sets.

> [!IMPORTANT]
> The key principle: a sample is useful only if it is **representative**, meaning it has approximately the same properties (of interest) as the full dataset. A small representative sample beats a huge biased one.

### Sampling methods

| Method | How it works | Use when |
|--------|--------------|----------|
| **Simple random sampling** | Every object has an equal chance of selection | Default choice when classes or groups are balanced |
| **Without replacement** | A selected object is removed from the pool | Usual choice; no duplicates in the sample |
| **With replacement** | A selected object stays in the pool and can be picked again | Bootstrap methods; the sample can contain duplicates |
| **Stratified sampling** | Split the data into groups (strata), then sample from each group | Groups of very different sizes; you need every group represented |
| **Cluster sampling** | Split the data into groups (clusters), pick some groups at random, and use every record in them | Records come in natural groups (stores, schools, cities) and reaching every group is costly |

### Why stratify? A worked example

A fraud dataset has **10,000** transactions: **9,800** legitimate and **200** fraudulent (2%). You draw a 5% sample (500 records).

```text
Simple random sample of 500:
  expected fraud cases = 500 × 0.02 = 10
  but any particular sample might contain 4, or 17 → the rare class is unreliable

Stratified sample, 5% from each stratum:
  legitimate: 9,800 × 0.05 = 490
  fraud:        200 × 0.05 =  10      → exactly the right proportion every time
```

Stratification can also deliberately **over-represent** a rare group: draw equal numbers from each class so that a classifier sees enough examples of the rare one. That changes the class proportions, and Module 08 shows how to account for it ([08-03](08-03-holdout-and-cross-validation.md)).

### Stratified vs. cluster sampling

Both methods start by splitting the data into groups. The difference is what gets chosen at random: **stratified sampling takes some records from all groups; cluster sampling takes all records from some groups**.

A retailer has **50** stores with **200** customers each (10,000 in total) and wants a sample of 1,000:

```text
Stratified:  20 random customers from each of the 50 stores   = 20 × 50  = 1,000
Cluster:     5 random stores, all 200 customers in each       = 5 × 200  = 1,000
```

| | Stratified | Cluster |
|---|---|---|
| **Chosen at random** | Records within each group | The groups themselves |
| **Groups represented** | All of them | Only the chosen ones |
| **Works best when** | Groups differ from each other but are similar inside | Each group is a small mix of the whole population |
| **Main benefit** | Precise; no group is missed | Cheap: you visit 5 stores instead of 50 |
| **Main risk** | You must know every record's group beforehand | Unrepresentative if the chosen groups are unusual |

If you pick random clusters and then draw a random sample *within* each one, it's called **two-stage cluster sampling**.

> [!NOTE]
> Cluster *sampling* is not *clustering*. In cluster sampling the groups already exist (stores, schools); clustering is the data mining task that discovers groups ([01-02](01-02-data-mining-tasks.md)).

---

## How Big Should the Sample Be?

There's a trade-off:

```text
   too small                                       too large
   ─────────────────────────────────────────────────────────►
   patterns lost or distorted        diminishing returns; slower processing
```

- A sample that's too small can **miss patterns entirely**. If a group makes up 1% of the data, a sample of 50 records will often contain none of it.
- Beyond a certain size, adding records barely changes the result but still costs time.

**Example: will the sample contain every group?** Suppose a dataset has 10 equally sized groups and you want at least one record from each. With a sample of 10 records, the probability of hitting all 10 groups is only about 0.04%. It passes 50% only at about 27 records and reaches about 95% at about 50. Small samples miss small groups far more often than intuition suggests.

### Progressive sampling

When you don't know the right size, start small and grow: train on 1%, 2%, 4%, 8%... of the data and watch the model's accuracy. When the accuracy curve flattens, more data has stopped helping and you can stop.

```text
accuracy
  │                 ●────●────●     ← plateau: extra data adds little
  │           ●
  │      ●
  │  ●
  └─────────────────────────────►  sample size
```

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Aggregation | Combine records or attributes into one (sum, mean, count...) |
| Change of scale | Move to a coarser unit: days → months, cities → countries |
| Representative sample | Has the same properties of interest as the full data |
| Simple random sample | Every object equally likely to be chosen |
| With / without replacement | Chosen objects can / cannot be chosen again |
| Stratified sample | Sample separately from each group |
| Cluster sample | Pick whole groups at random and use every record in them |
| Progressive sampling | Grow the sample until accuracy stops improving |

## Common Mistakes

- Sampling at random from highly imbalanced data and ending up with almost none of the rare class.
- Confusing stratified with cluster sampling. Stratified takes some records from every group; cluster takes every record from some groups.
- Aggregating at the wrong level and hiding the pattern you were looking for.
- Summing attributes that aren't additive (summing temperatures, averaging counts across unequal periods).
- Assuming a large sample is automatically representative. A huge sample from a biased source is still biased.

---

> **Exercises:** [03 · Data Preprocessing exercises](../02-exercises/03-preprocessing-exe.md)
>
> **Quiz:** [Module 03 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=03)

---

⬅️ Previous: [02-03: Data Quality](02-03-data-quality.md)  
➡️ Next: [03-02: Discretization & Encoding](03-02-discretization-and-encoding.md)
