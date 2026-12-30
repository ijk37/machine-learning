# 03-03: Normalization & Transformation

Suppose you compare two loan applicants by income (tens of thousands of dollars) and number of credit cards (0 to 10). In a distance calculation, a $1,000 income gap swamps any difference in cards, so the model effectively ignores the second attribute. **Attribute transformations** fix this by rescaling or reshaping values. This lesson covers min-max normalization, z-score standardization, decimal scaling, simple functional transforms, and the rule that prevents the most common leak in machine learning.

---

## Why Rescale?

```text
Applicant   Income ($)   Credit cards
A           52,000       1
B           53,000       9
C           60,000       1

Euclidean distance A–B = √(1000² + 8²)  ≈ 1000.03
Euclidean distance A–C = √(8000² + 0²)  = 8000
→ "A is much closer to B", even though B has eight more cards.
```

Rescaling puts attributes on comparable ranges so that each one gets a fair say. It matters for any method that uses **distances** (k-NN, clustering) or **gradients** (linear and logistic regression trained by gradient descent, neural networks). Decision trees and Naive Bayes don't need it, because they compare values within one attribute at a time.

---

## Min-Max Normalization

Map the observed range `[min, max]` linearly onto a new range `[new_min, new_max]`:

```text
v′ = (v − min) / (max − min) × (new_max − new_min) + new_min

For the usual [0, 1] range:     v′ = (v − min) / (max − min)
```

**Worked example:** incomes range from **$20,000** to **$120,000**. Normalize v = $65,000.

```text
[0, 1]:    v′ = (65,000 − 20,000) / (120,000 − 20,000) = 45,000 / 100,000 = 0.45
[−1, 1]:   v′ = 0.45 × (1 − (−1)) + (−1) = 0.90 − 1 = −0.10
```

Properties:

- Preserves the **shape** of the distribution and the order of values; it only shifts and stretches.
- Results land exactly in the target range, which suits neural network inputs.
- ⚠ **Sensitive to outliers.** One income of $5,000,000 becomes the new max and squashes everyone else near 0.
- ⚠ New data outside the original `[min, max]` maps **outside** `[0, 1]`. That's usually fine; clipping is an option if the model requires the range.

---

## Z-Score Standardization

Center on the mean and divide by the standard deviation:

```text
z = (v − μ) / σ
```

The result has mean 0 and standard deviation 1. A z-score says **how many standard deviations** a value is from the mean.

**Worked example:** test scores `55, 60, 70, 75, 90`.

```text
μ = (55 + 60 + 70 + 75 + 90) / 5 = 70
σ = √[((−15)² + (−10)² + 0² + 5² + 20²) / 5] = √(750 / 5) = √150 ≈ 12.25

z(90) = (90 − 70) / 12.25 ≈ +1.63
z(55) = (55 − 70) / 12.25 ≈ −1.22
```

(This uses the population standard deviation, dividing by n. Libraries differ; some divide by n − 1, which gives σ ≈ 13.69 here. Either is fine as long as you're consistent.)

| | Min-max | Z-score |
|---|---|---|
| **Output range** | Fixed, e.g. [0, 1] | Unbounded, mostly within ±3 |
| **Outliers** | Squash everyone else | Less affected, but still pull μ and σ |
| **Needs known bounds** | Yes | No |
| **Typical use** | Neural network inputs, image pixels | Distance methods, regression, when bounds are unknown or outliers exist |

### Decimal scaling

Divide by a power of 10 so the largest absolute value falls below 1:

```text
v′ = v / 10^j     where j is the smallest integer with max|v′| < 1
values up to 986  →  divide by 1,000  →  0.986 at most
```

It's simple and easy to reverse, but less common than the other two.

---

## Functional Transformations

Sometimes you change the **shape** of a distribution, not just its scale:

| Transform | Use when | Example |
|-----------|----------|---------|
| `log(x)` or `log(1 + x)` | Strong right skew; multiplicative effects | Income, city population, word counts |
| `√x` | Moderate skew; counts | Number of visits |
| `1/x` | Rates expressed the "wrong way round" | Seconds per task → tasks per second |
| `|x|`, `x²` | The sign doesn't matter, only the magnitude | Deviation from a target |

```text
Income ($):   20k   30k   45k   60k   2,000k        ← one huge value dominates
log10:        4.30  4.48  4.65  4.78  6.30          ← spread is now usable
```

---

## The Leakage Rule: Fit on Training Data Only

Every transformation above has **parameters** learned from data: min and max, μ and σ, bin boundaries, imputation values. Compute those parameters from the **training set only**, then apply the same numbers to the test set (and to new data in production).

```text
WRONG                                        RIGHT
─────                                        ─────
normalize(all data)                          split → train | test
split → train | test                         params = fit(train)      # min, max, μ, σ ...
train model, test model                      train′ = apply(params, train)
                                             test′  = apply(params, test)
                                             train model on train′, evaluate on test′
```

If you normalize before splitting, the test set's values have influenced the training data. Your evaluation is then slightly optimistic, because the model has had a peek at the test distribution. In cross-validation ([08-03](08-03-holdout-and-cross-validation.md)) the same rule applies **inside every fold**.

> [!IMPORTANT]
> Data leakage rarely crashes anything. It just makes your reported accuracy better than the accuracy you'll actually get. That's what makes it dangerous.

---

## Quick Reference

| Method | Formula | Range |
|--------|---------|-------|
| Min-max to [0, 1] | `(v − min) / (max − min)` | [0, 1] on training data |
| Min-max to [a, b] | `(v − min) / (max − min) × (b − a) + a` | [a, b] |
| Z-score | `(v − μ) / σ` | Mean 0, SD 1 |
| Decimal scaling | `v / 10^j` | (−1, 1) |
| Log | `log(1 + v)` | Compresses large values |

## Common Mistakes

- Forgetting to scale before k-NN or gradient descent, so the largest-unit attribute dominates.
- Using min-max on data with extreme outliers.
- Fitting the scaler (or imputer, or binner) on the full dataset before splitting.
- Scaling the test set with its **own** min/max or μ/σ instead of the training set's.
- Scaling for decision trees, which gains nothing.

---

> **Exercises:** [03 · Data Preprocessing exercises](../02-exercises/03-preprocessing-exe.md)
>
> **Quiz:** [Module 03 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=03)
>
> **Project:** [02 · Preprocessing Toolkit](../04-projects/02-preprocessing-toolkit/README.md)

---

⬅️ Previous: [03-02: Discretization & Encoding](03-02-discretization-and-encoding.md)  
➡️ Next: [03-04: Dimensionality Reduction & Feature Selection](03-04-dimensionality-and-feature-selection.md)
