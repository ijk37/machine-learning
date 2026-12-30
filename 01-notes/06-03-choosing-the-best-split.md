# 06-03: Gain, Gain Ratio & Gini Split

Impurity measures describe a single node. To choose a split, you compare the impurity **before** the split (the parent) with the impurity **after** it (the children, weighted by size). This lesson turns that comparison into the three standard split criteria: **information gain**, **gain ratio**, and the **Gini split**, and works through each on the churn data, including a continuous attribute.

---

## The General Recipe

For a parent node with n records split into k children with n₁, ..., n_k records:

```text
Impurity after split = Σⱼ (nⱼ / n) × Impurity(childⱼ)        ← weighted average of the children

Gain = Impurity(parent) − Impurity after split               ← choose the split with the LARGEST gain
```

Because the parent's impurity is the same for every candidate split, **maximizing the gain** is the same as **minimizing the weighted child impurity**.

---

## Information Gain (Entropy)

```text
Gain_split = Entropy(parent) − Σⱼ (nⱼ / n) Entropy(childⱼ)
```

Used by **ID3** and **C4.5**. Choose the attribute with the **highest** gain.

### Worked example: the root of the churn tree

Parent: 4 Yes, 6 No → Entropy = 0.971 (from [06-02](06-02-impurity-measures.md)).

**Split on Contract** (2 branches):

```text
Monthly: 6 records (4 Yes, 2 No) → Entropy = −(4/6 log₂ 4/6 + 2/6 log₂ 2/6) = 0.918
Annual:  4 records (0 Yes, 4 No) → Entropy = 0

Weighted = (6/10)(0.918) + (4/10)(0) = 0.551
Gain     = 0.971 − 0.551 = 0.420
```

**Split on Visits** (2 branches):

```text
Low:  5 records (3 Yes, 2 No) → Entropy = 0.971
High: 5 records (1 Yes, 4 No) → Entropy = 0.722

Weighted = (5/10)(0.971) + (5/10)(0.722) = 0.846
Gain     = 0.971 − 0.846 = 0.125
```

**Split on Age** (3 branches):

```text
Young:  4 records (2 Yes, 2 No) → Entropy = 1.000
Middle: 3 records (1 Yes, 2 No) → Entropy = 0.918
Senior: 3 records (1 Yes, 2 No) → Entropy = 0.918

Weighted = (4/10)(1.000) + (3/10)(0.918) + (3/10)(0.918) = 0.951
Gain     = 0.971 − 0.951 = 0.020
```

| Attribute | Weighted entropy | Information gain |
|-----------|------------------|------------------|
| **Contract** | 0.551 | **0.420** ← best |
| Visits | 0.846 | 0.125 |
| Age | 0.951 | 0.020 |

---

## The Problem with Many-Valued Attributes

Suppose the table also had a **Member ID** column. Splitting on it creates 10 children with one record each, every one of them pure:

```text
Weighted entropy = Σ (1/10)(0) = 0
Gain = 0.971 − 0 = 0.971          ← the MAXIMUM possible gain, beating Contract
```

The ID split is useless for prediction (no new member will ever share an ID), yet information gain rates it best. Information gain is **biased toward attributes with many values**, because splitting data into many tiny pieces makes each piece look pure.

## Gain Ratio (C4.5's Fix)

Divide the gain by the **split information**, the entropy of the split proportions themselves:

```text
SplitINFO = −Σⱼ (nⱼ / n) log₂ (nⱼ / n)

GainRatio = Gain_split / SplitINFO
```

SplitINFO is large when a split creates many evenly sized children, so it penalizes exactly the splits that information gain over-rewards.

| Attribute | Gain | SplitINFO | Gain ratio |
|-----------|------|-----------|------------|
| **Contract** (6, 4) | 0.420 | −(0.6 log₂ 0.6 + 0.4 log₂ 0.4) = 0.971 | **0.433** ← best |
| Member ID (1 × 10) | 0.971 | log₂ 10 = 3.322 | 0.292 |
| Visits (5, 5) | 0.125 | 1.000 | 0.125 |
| Age (4, 3, 3) | 0.020 | 1.571 | 0.013 |

Contract wins again, and the ID column drops behind it.

> [!NOTE]
> C4.5 in practice computes gain ratio only for attributes whose information gain is at least average, because a split with very small SplitINFO can produce a misleadingly large ratio.

---

## Gini Split (CART)

```text
Gini_split = Σⱼ (nⱼ / n) Gini(childⱼ)        ← choose the LOWEST Gini_split
```

Parent Gini = 0.48.

```text
Contract: Monthly (4, 2) → Gini = 1 − (4/6)² − (2/6)² = 0.444;  Annual (0, 4) → 0
          Gini_split = (6/10)(0.444) + (4/10)(0) = 0.267    (reduction 0.48 − 0.267 = 0.213)

Visits:   Low (3, 2) → 0.48;  High (1, 4) → 0.32
          Gini_split = (0.5)(0.48) + (0.5)(0.32) = 0.400    (reduction 0.080)

Age:      Young 0.5, Middle 0.444, Senior 0.444
          Gini_split = 0.4(0.5) + 0.3(0.444) + 0.3(0.444) = 0.467   (reduction 0.013)
```

Gini agrees: **Contract** has the lowest Gini split. Gini and entropy disagree only occasionally, and the resulting trees are usually very similar.

> [!TIP]
> Watch the direction. You want the **highest** information gain or gain ratio, but the **lowest** weighted child impurity or Gini split.

---

## Splitting a Continuous Attribute

Add each member's **tenure** in months:

| Member | 6 | 1 | 2 | 10 | 8 | 3 | 9 | 4 | 7 | 5 |
|--------|---|---|---|----|---|---|---|---|---|---|
| Tenure | 2 | 3 | 5 | 6 | 12 | 14 | 18 | 20 | 26 | 30 |
| Churn | Yes | Yes | Yes | No | Yes | No | No | No | No | No |

Candidate thresholds are the midpoints between adjacent values: 2.5, 4, 5.5, 9, 13, 16, 19, 23, 28.

| Threshold v | ≤ v (Yes, No) | > v (Yes, No) | Weighted entropy | Gain | Gini split |
|-------------|---------------|---------------|------------------|------|------------|
| 2.5 | (1, 0) | (3, 6) | 0.826 | 0.144 | 0.400 |
| 4 | (2, 0) | (2, 6) | 0.649 | 0.322 | 0.300 |
| 5.5 | (3, 0) | (1, 6) | 0.414 | 0.557 | 0.171 |
| 9 | (3, 1) | (1, 5) | 0.715 | 0.256 | 0.317 |
| **13** | **(4, 1)** | **(0, 5)** | **0.361** | **0.610** | **0.160** |
| 16 | (4, 2) | (0, 4) | 0.551 | 0.420 | 0.267 |
| 19 | (4, 3) | (0, 3) | 0.690 | 0.281 | 0.343 |
| 23 | (4, 4) | (0, 2) | 0.800 | 0.171 | 0.400 |
| 28 | (4, 5) | (0, 1) | 0.892 | 0.079 | 0.444 |

The best test is **Tenure ≤ 13** (gain 0.610), which beats every categorical attribute, so a tree would put it at the root. Notice the sweep: moving the threshold one record to the right changes the class counts by exactly one, so all candidates can be scored in a single pass over the sorted values.

---

## Quick Reference

| Criterion | Formula | Pick the |
|-----------|---------|----------|
| Information gain | `Entropy(parent) − Σ (nⱼ/n) Entropy(childⱼ)` | Highest |
| Split information | `−Σ (nⱼ/n) log₂(nⱼ/n)` | (denominator) |
| Gain ratio | `Gain / SplitINFO` | Highest |
| Gini split | `Σ (nⱼ/n) Gini(childⱼ)` | Lowest |
| Continuous threshold | Midpoints of sorted adjacent values | Best impurity |

## Common Mistakes

- Averaging child impurities without weighting by child size.
- Choosing the lowest gain or the highest Gini split (backwards).
- Trusting information gain on an ID-like attribute.
- Forgetting to subtract from the parent's impurity when asked for the gain (the weighted child impurity alone isn't the gain).
- Testing every distinct value as a threshold instead of the midpoints between them.

---

> **Exercises:** [06 · Decision Trees exercises](../02-exercises/06-decision-trees-exe.md)
>
> **Quiz:** [Module 06 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=06)
>
> **Project:** [05 · Decision Tree from Scratch](../04-projects/05-decision-tree-from-scratch/README.md)

---

⬅️ Previous: [06-02: Impurity: Entropy, Gini & Error](06-02-impurity-measures.md)  
➡️ Next: [06-04: Trees in Practice](06-04-trees-in-practice.md)
