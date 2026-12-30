# 04-01: Distance Measures

"Find the most similar customers", "classify this patient like the closest past cases", "group these documents by topic": all of these need a number that says how alike two records are. **Proximity** is the umbrella term for that number. It comes in two flavors: a **distance** (dissimilarity) is small when records are alike, and a **similarity** is large when they are. This lesson covers the distance measures for numeric data; [04-02](04-02-similarity-measures.md) covers similarities.

---

## Records as Points

With n numeric attributes, each record is a point (a vector) in n-dimensional space:

```text
x = (x₁, x₂, ..., xₙ)          y = (y₁, y₂, ..., yₙ)

        attr 2
          │      ● y = (4, 5)
          │     /│
          │    / │  4
          │   /  │
          │  ●───┘
          │  x = (1, 1)   3
          └────────────── attr 1
   Euclidean (straight line) = 5;  Manhattan (along the grid) = 3 + 4 = 7
```

---

## The Minkowski Family

Most numeric distances are special cases of the **Minkowski distance**:

```text
d(x, y) = ( Σₖ |xₖ − yₖ|^r )^(1/r)
```

| r | Name | Formula | Intuition |
|---|------|---------|-----------|
| 1 | **City block / Manhattan / L1** | `Σ |xₖ − yₖ|` | Walking a street grid; total of the absolute differences |
| 2 | **Euclidean / L2** | `√ Σ (xₖ − yₖ)²` | Straight-line ("as the crow flies") distance |
| ∞ | **Supremum / Chebyshev / L∞** | `maxₖ |xₖ − yₖ|` | Only the single largest difference counts |

> [!NOTE]
> Don't confuse **r** (the order of the distance) with **n** (the number of attributes). Any r works for any n.

### Worked example

Two records with four attributes: **p = (1, 4, 2, 6)** and **q = (3, 1, 2, 2)**.

```text
absolute differences |pₖ − qₖ|:   2   3   0   4

L1  (r = 1):  2 + 3 + 0 + 4                       = 9
L2  (r = 2):  √(4 + 9 + 0 + 16) = √29             ≈ 5.385
L3  (r = 3):  (8 + 27 + 0 + 64)^(1/3) = 99^(1/3)  ≈ 4.626
L∞  (r = ∞):  max(2, 3, 0, 4)                     = 4
```

Notice the pattern: **L1 ≥ L2 ≥ L3 ≥ ... ≥ L∞**. As r grows, the largest difference dominates more and more until it's the only one left.

### Which one to use?

| Measure | Choose it when |
|---------|----------------|
| **Euclidean** | The default for dense, continuous data on comparable (scaled) attributes; k-NN and k-means use it |
| **Manhattan** | Movement really happens along axes (grids, warehouse aisles), or you want one large difference to count less than in Euclidean (no squaring), which makes it more robust to outliers |
| **Supremum** | Only the worst attribute matters ("every dimension must be within tolerance") |

---

## What Makes a Distance a Metric?

A distance d is a **metric** if, for all records x, y, z:

| Property | Statement | Meaning |
|----------|-----------|---------|
| **Positivity** | `d(x, y) ≥ 0`, and `d(x, y) = 0` only if `x = y` | Distances are never negative; only identical records are 0 apart |
| **Symmetry** | `d(x, y) = d(y, x)` | The distance from x to y equals the distance from y to x |
| **Triangle inequality** | `d(x, z) ≤ d(x, y) + d(y, z)` | A detour is never shorter than the direct route |

All Minkowski distances with r ≥ 1 are metrics. The triangle inequality is practically useful: search structures like k-d trees and ball trees rely on it to skip whole regions of the data during a nearest-neighbor search.

Not every useful dissimilarity is a metric. "1 − cosine similarity" breaks the triangle inequality, and so do many set-difference measures, and they're still widely used.

---

## Two Practical Rules

### 1. Scale first

All Minkowski distances add up raw differences, so an attribute measured in large units dominates:

```text
Customer  Age   Income ($)
A          25   40,000
B          60   41,000
C          26   55,000

Raw Euclidean:  d(A, B) ≈ 1,000.6    d(A, C) ≈ 15,000.0   → "A is like B"
After min-max scaling both attributes to [0, 1] (over these three customers):
                d(A, B) ≈ 1.00       d(A, C) ≈ 1.00       → age now counts
```

Normalize or standardize before computing distances ([03-03](03-03-normalization-and-transformation.md)).

### 2. Skip the square root when you only compare

To find a nearest neighbor you only need to **rank** distances, and `√` doesn't change the order. Comparing squared Euclidean distances gives the same answer and saves a square root per pair.

---

## Distance Between Distributions: Mahalanobis (Preview)

Euclidean distance treats every direction equally. When attributes are **correlated** (height and weight, say), a point that lies along the main trend is less unusual than one the same Euclidean distance away *across* the trend. The **Mahalanobis distance** accounts for that by using the covariance matrix Σ:

```text
d_M(x, y) = √[ (x − y)ᵀ Σ⁻¹ (x − y) ]
```

If the attributes are uncorrelated and standardized, it reduces to Euclidean distance. It's mostly used in anomaly detection.

---

## Quick Reference

| Measure | Formula | Example (p, q above) |
|---------|---------|----------------------|
| Manhattan (L1) | `Σ |xₖ − yₖ|` | 9 |
| Euclidean (L2) | `√Σ (xₖ − yₖ)²` | 5.385 |
| Supremum (L∞) | `max |xₖ − yₖ|` | 4 |
| Minkowski (Lr) | `(Σ |xₖ − yₖ|^r)^(1/r)` | L3 = 4.626 |

## Common Mistakes

- Computing distances on unscaled attributes.
- Mixing up r (order of the distance) and n (number of dimensions).
- Forgetting the absolute value in L1 (differences can cancel otherwise).
- Using Euclidean distance on one-hot or sparse document data, where cosine or Jaccard usually fit better ([04-03](04-03-choosing-a-proximity-measure.md)).
- Assuming every dissimilarity measure satisfies the triangle inequality.

---

> **Exercises:** [04 · Similarity & Distance exercises](../02-exercises/04-similarity-exe.md)
>
> **Quiz:** [Module 04 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=04)
>
> **Project:** [03 · Similarity Search](../04-projects/03-similarity-search/README.md)

---

⬅️ Previous: [03-04: Dimensionality Reduction & Feature Selection](03-04-dimensionality-and-feature-selection.md)  
➡️ Next: [04-02: Similarity: Binary, Sets & Vectors](04-02-similarity-measures.md)
