# 03-02: Discretization & Encoding

Algorithms are picky about input types. Rule learners and categorical Naive Bayes want **categories**; k-NN, regression, and neural networks want **numbers**. Discretization converts continuous attributes into categories, and encoding (binarization, one-hot) converts categories into numbers. This lesson covers both directions and the traps in each.

---

## Discretization: Numbers → Categories

**Discretization** splits the range of a continuous attribute into intervals (**bins**) and replaces each value with its bin label.

```text
age:   23   37   45   61   19   52        →        young  middle  middle  old  young  old
```

### Why discretize?

- The algorithm needs categorical input (rules, categorical Naive Bayes, association analysis).
- To simplify or smooth the data and reduce the effect of small measurement errors.
- To make a model easier to read ("income = high" rather than "income > 87,312.5").

Two decisions are involved: **how many bins** (k), and **where to put the boundaries**. Unsupervised methods decide using the values alone; supervised methods also use the class labels.

---

## Equal-Width Binning (unsupervised)

Split the range into k intervals of the **same width**:

```text
width = (max − min) / k
bin i covers  [min + (i−1)·width,  min + i·width)      (the last bin includes max)
```

**Worked example:** nine values `3, 7, 8, 12, 15, 18, 21, 24, 27` with k = 3.

```text
width = (27 − 3) / 3 = 8
Bin 1: [3, 11)    → 3, 7, 8        (3 values)
Bin 2: [11, 19)   → 12, 15, 18     (3 values)
Bin 3: [19, 27]   → 21, 24, 27     (3 values)
```

Now add one outlier, `95`, and bin again with k = 3:

```text
width = (95 − 3) / 3 = 30.67
Bin 1: [3, 33.67)       → 3, 7, 8, 12, 15, 18, 21, 24, 27   (9 values)
Bin 2: [33.67, 64.33)   → (empty)                           (0 values)
Bin 3: [64.33, 95]      → 95                                (1 value)
```

> [!WARNING]
> **Equal-width binning is sensitive to outliers.** One extreme value stretches every bin, crams almost everything into one of them, and leaves others empty. Deal with outliers first, or use equal-frequency bins.

---

## Equal-Frequency (Equal-Depth) Binning (unsupervised)

Choose boundaries so that each bin holds (about) the **same number of values**.

With the ten values above (outlier included) and k = 3, sort them and cut after roughly every third value:

```text
sorted: 3  7  8  12 │ 15  18  21 │ 24  27  95
        Bin 1 (4)     Bin 2 (3)    Bin 3 (3)
```

The outlier lands in the top bin without distorting the others. The cost: bin **widths** now vary a lot ([3, 12] vs. [24, 95]), and identical values must stay together, so the counts can't always be exactly equal.

| | Equal width | Equal frequency |
|---|---|---|
| **Bins have equal...** | Width | Number of values |
| **Outliers** | Distort every bin | Absorbed into an end bin |
| **Interpretable boundaries** | Yes (round numbers) | Less so |
| **Uses class labels?** | No | No |

---

## Supervised (Entropy-Based) Discretization

Unsupervised methods can split right through the middle of a class. **Supervised** methods choose boundaries that keep each bin as **pure** as possible with respect to the class:

```text
value:  1   2   3   4   5   6   7   8   9   10
class:  N   N   N   N   Y   Y   Y   Y   N   N
                      │               │
          best cuts: 4.5            8.5    → bins are pure: {N}, {Y}, {N}
```

The usual criterion is the **entropy** (impurity) of the classes in each bin, the same measure decision trees use to choose splits ([06-02](06-02-impurity-measures.md)). Split where the weighted entropy drops most, and repeat until the drop is no longer worthwhile.

---

## Binarization & One-Hot Encoding: Categories → Numbers

### The problem with integer codes

Coding `Plan ∈ {Basic, Plus, Premium}` as `1, 2, 3` tells a distance- or weight-based algorithm that Premium is "three times" Basic and that Plus sits exactly halfway between them. For a nominal attribute that's false, and the model will learn from the false structure.

### One-hot encoding

A nominal attribute with k values becomes **k binary columns**, exactly one of which is 1:

```text
Plan       →   Plan_Basic   Plan_Plus   Plan_Premium
Basic              1            0             0
Premium            0            0             1
Plus               0            1             0
```

Every pair of distinct values is now the same distance apart (√2 in Euclidean distance), so no false order is implied. The cost is **more dimensions**, and they're sparse. An attribute with 3,000 values (zip codes) becomes 3,000 mostly-zero columns.

> [!TIP]
> Some libraries drop one of the k columns ("dummy coding", k − 1 columns), because the last one is implied by the others. Linear regression needs that to avoid a redundant column; trees and neural networks don't care.

### Encoding ordinal attributes

For ordinal attributes, the order *is* real information, so you can map values to ranks: `{low, medium, high} → {0, 1, 2}` (or rescale the ranks to [0, 1]). Be aware this still assumes equal gaps.

### Binarization of counts and continuous values

**Binarization** maps a value to 0 or 1 with a threshold: "purchased more than 0 times" → 1, or "glucose > 125" → 1. It's how you build presence/absence (asymmetric binary) data for association analysis.

---

## Which Algorithms Need What?

| Algorithm | Continuous attributes | Nominal attributes |
|-----------|-----------------------|--------------------|
| Decision tree | Handled directly (threshold splits) | Handled directly |
| Naive Bayes | Gaussian model, or discretize | Handled directly |
| Rule learners | Discretize, or threshold conditions | Handled directly |
| k-NN, clustering | Scale them ([03-03](03-03-normalization-and-transformation.md)) | One-hot encode |
| Linear / logistic regression | Scale them (for gradient descent) | One-hot encode |
| Neural networks | Scale them | One-hot encode |

---

## Quick Reference

| Technique | Formula / idea | Watch out for |
|-----------|----------------|---------------|
| Equal width | `width = (max − min) / k` | Outliers stretch the bins |
| Equal frequency | Same number of values per bin | Uneven, less readable widths |
| Supervised (entropy) | Cut where class impurity drops most | Must be done on training data only |
| One-hot | k values → k binary columns | Many sparse dimensions |
| Ordinal mapping | Values → ranks 0, 1, 2, ... | Assumes equal gaps |
| Binarization | Threshold → 0/1 | Choosing the threshold |

## Common Mistakes

- Using equal-width bins on data with outliers.
- Encoding nominal values as integers for a distance-based or linear model.
- One-hot encoding an ID-like attribute with thousands of values.
- Choosing supervised bin boundaries using the test set's labels (that leaks the answers).
- Forgetting that decision trees and Naive Bayes don't need one-hot encoding at all.

---

> **Exercises:** [03 · Data Preprocessing exercises](../02-exercises/03-preprocessing-exe.md)
>
> **Quiz:** [Module 03 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=03)
>
> **Project:** [02 · Preprocessing Toolkit](../04-projects/02-preprocessing-toolkit/README.md)

---

⬅️ Previous: [03-01: Aggregation & Sampling](03-01-aggregation-and-sampling.md)  
➡️ Next: [03-03: Normalization & Transformation](03-03-normalization-and-transformation.md)
