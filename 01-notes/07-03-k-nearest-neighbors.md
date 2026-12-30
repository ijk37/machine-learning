# 07-03: k-Nearest Neighbors

"If it walks like a duck and quacks like a duck, it's probably a duck." k-nearest neighbors (k-NN) classifies a new record by finding the training records most similar to it and letting them vote. There's no training step at all: the "model" is the training data. This lesson covers the algorithm, the choice of k, distance weighting, why scaling is essential, and when k-NN is (and isn't) a good choice.

---

## Instance-Based, Lazy Learning

| | Eager learners (trees, rules, Naive Bayes, networks) | Lazy learners (k-NN) |
|---|---|---|
| **Training** | Build a model that summarizes the data | Just store the training records |
| **Prediction** | Apply the model: fast | Compare the new record to every stored record: slow |
| **Adding new data** | Usually retrain | Just add the records |

A simpler relative is the **rote classifier**, which memorizes the training data and classifies a new record only if it exactly matches a stored one. That rarely happens, so k-NN relaxes "exact match" to "nearest match".

---

## The Algorithm

```text
To classify a new record z:
  1. Compute the distance from z to every training record.
  2. Take the k training records with the smallest distances: the nearest neighbors.
  3. Predict the majority class among those k neighbors.
```

```text
            −                       k = 1: nearest is "−"         → predict −
        +       −                   k = 3: two "+", one "−"       → predict +
     +     ?  +                     k = 7: three "+", four "−"    → predict −
        −       −
            −   +                  The answer depends on k.
```

Everything about proximity from Module 04 applies: Euclidean distance for scaled numeric data, other measures for other data types.

> [!TIP]
> To find the nearest neighbors you only need to **rank** distances, so you can skip the square root in Euclidean distance.

---

## Choosing k

| k | Behavior | Risk |
|---|----------|------|
| **Too small** (k = 1) | Follows every quirk of the training data | Sensitive to noise and mislabeled records: **overfitting** |
| **Too large** | Neighborhood reaches far into other classes | Boundary blurs; with k = N it always predicts the majority class: **underfitting** |

```text
error
  │ ●                              ● test error: U-shaped
  │   ●                         ●
  │     ●  ●                 ●
  │          ●  ●  ●  ●  ●
  │  ○  ○  ○  ○  ○  ○  ○  ○  ○  ○   training error (0 at k = 1: each record is its own neighbor)
  └──────────────────────────────── k
     1  3  5  7  9 ...
```

Practical rules:

- Choose k by **cross-validation** ([08-03](08-03-holdout-and-cross-validation.md)): try several values and keep the best validated one.
- For two classes, use an **odd** k to avoid ties.
- A common starting point is k ≈ √N, refined by validation.

### Distance-weighted voting

Plain majority voting lets a far neighbor count as much as a very close one. **Weighting** each neighbor's vote by its closeness fixes that:

```text
weight wᵢ = 1 / dᵢ²            (closer neighbors count much more)
predict the class with the largest total weight
```

With distance weighting, the choice of k matters less, because far neighbors contribute little.

---

## Scaling Is Not Optional

k-NN is entirely driven by distances, so unscaled attributes are its biggest pitfall.

### Worked example

Predict whether a customer buys a product from age and income. Query: **Q = (age 44, income $60,000)**.

| Record | Age | Income ($) | Buys? |
|--------|-----|-----------|-------|
| A | 25 | 62,000 | No |
| B | 45 | 30,000 | Yes |
| C | 38 | 85,000 | No |
| D | 50 | 55,000 | Yes |
| E | 23 | 58,000 | No |
| F | 42 | 40,000 | Yes |

**Raw Euclidean distances** (income in dollars dominates completely):

```text
A: √(19² + 2,000²)  ≈ 2,000      E: √(21² + 2,000²) ≈ 2,000      D: √(6² + 5,000²) ≈ 5,000
F: ≈ 20,000     C: ≈ 25,000     B: ≈ 30,000
k = 3 nearest: A (No), E (No), D (Yes)  → predict No
```

Age differences of 20 years are invisible next to income differences in the thousands.

**After min-max scaling** each attribute to [0, 1] (age range 23–50, income range $30k–$85k), Q = (0.778, 0.545):

```text
D = (1.000, 0.455): distance 0.240        F = (0.704, 0.182): distance 0.371
C = (0.556, 1.000): distance 0.506        B = (0.815, 0.000): distance 0.547
A = (0.074, 0.582): distance 0.705        E = (0.000, 0.509): distance 0.779
k = 3 nearest: D (Yes), F (Yes), C (No)  → predict Yes
```

The prediction **flips** once both attributes get a fair say. With distance weighting (w = 1/d²), the vote is Yes ≈ 24.6 vs. No ≈ 3.9: an even clearer Yes.

---

## Other Practical Issues

| Issue | Effect | Remedy |
|-------|--------|--------|
| **Irrelevant attributes** | They add noise to every distance (k-NN assumes all attributes are equally important) | Feature selection, or attribute weights |
| **High dimensionality** | Distances concentrate; "nearest" loses meaning | Reduce dimensions ([03-04](03-04-dimensionality-and-feature-selection.md)) |
| **Slow prediction** | Each query scans all N records | Index structures such as **k-d trees** or ball trees; approximate search |
| **Memory** | All training data must be kept | Keep only the records near the class boundaries (condensing / editing) |
| **Categorical attributes** | No numeric difference | One-hot encode, or use a mixed-type measure ([04-03](04-03-choosing-a-proximity-measure.md)) |

### Decision boundaries

k-NN can model boundaries of **any shape**. With k = 1, each training record owns the region of space closer to it than to any other record, which is a **Voronoi diagram**. Larger k smooths the boundary.

---

## When to Use k-NN

| Good fit | Poor fit |
|----------|----------|
| Irregular, nonlinear class boundaries | Very large datasets with real-time prediction needs |
| Small-to-medium datasets | Many irrelevant or high-dimensional attributes |
| Data that keeps arriving (just add it) | Attributes on scales you can't normalize sensibly |
| You want a simple, strong baseline | You need a compact, explainable model |

k-NN also works for **regression**: predict the average (or distance-weighted average) of the neighbors' target values.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| k-NN | Predict the majority class among the k nearest training records |
| Lazy learner | No model built; all work at prediction time |
| Small k / large k | Overfits (noisy) / underfits (blurry) |
| Distance weighting | Vote weight `1/d²` |
| Voronoi diagram | The decision regions of 1-NN |
| k-d tree | Index that speeds up neighbor search |

## Common Mistakes

- Running k-NN on unscaled attributes.
- Evaluating k = 1 on the training data and seeing 100% accuracy (each record is its own nearest neighbor).
- Using an even k for two classes and getting ties.
- Keeping irrelevant attributes in the distance.
- Choosing k by looking at test-set accuracy instead of cross-validation.

---

> **Exercises:** [07 · Bayes & Nearest Neighbors exercises](../02-exercises/07-bayes-knn-exe.md)
>
> **Quiz:** [Module 07 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=07)
>
> **Project:** [07 · k-NN & Choosing k](../04-projects/07-knn-and-choosing-k/README.md)

---

⬅️ Previous: [07-02: Naive Bayes in Practice](07-02-naive-bayes.md)  
➡️ Next: [08-01: Confusion Matrix & Metrics](08-01-confusion-matrix-and-metrics.md)
