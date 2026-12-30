# 09-03: Evaluating Regression

A regression model predicts numbers, so "accuracy" in the classification sense doesn't apply: a prediction of 72.4 for a true value of 72.7 is neither right nor wrong, just close. This lesson covers the standard error measures (SSE, MSE, RMSE, MAE), the R² statistic, how to read residuals, and why outliers deserve special attention.

---

## Error Measures

For n records with true values yᵢ and predictions ŷᵢ:

| Measure | Formula | Units | Notes |
|---------|---------|-------|-------|
| **SSE** (sum of squared errors) | `Σ (yᵢ − ŷᵢ)²` | target² | What least squares minimizes; grows with n |
| **MSE** (mean squared error) | `SSE / n` | target² | Average squared error; comparable across dataset sizes |
| **RMSE** (root mean squared error) | `√MSE` | **target** | Typical size of an error, in the original units |
| **MAE** (mean absolute error) | `Σ |yᵢ − ŷᵢ| / n` | **target** | Less sensitive to large errors than RMSE |

### Worked example: the study-hours model

From [09-01](09-01-linear-regression.md), `ŷ = 46.24 + 4.404x`:

| Hours x | Actual y | Predicted ŷ | Residual y − ŷ | Squared |
|---------|----------|-------------|----------------|---------|
| 2 | 55 | 55.05 | −0.05 | 0.00 |
| 3 | 60 | 59.46 | +0.54 | 0.29 |
| 5 | 68 | 68.26 | −0.26 | 0.07 |
| 7 | 77 | 77.07 | −0.07 | 0.00 |
| 9 | 84 | 85.88 | −1.88 | 3.53 |
| 10 | 92 | 90.28 | +1.72 | 2.96 |

```text
SSE  ≈ 6.85
MSE  = 6.85 / 6 ≈ 1.14
RMSE = √1.14    ≈ 1.07 points      ← a typical prediction is off by about one point
MAE  ≈ 0.75 points
```

> [!TIP]
> RMSE is always at least as large as MAE. A big gap between them means a few large errors dominate; similar values mean errors are evenly sized.

---

## R²: The Coefficient of Determination

R² compares your model with the simplest possible one: always predicting the mean ȳ.

```text
SST = Σ (yᵢ − ȳ)²              total variation in y (the error of "always predict ȳ")
SSE = Σ (yᵢ − ŷᵢ)²             variation left unexplained by the model

R² = 1 − SSE / SST
```

For the example, SST = Σ(yᵢ − 72.667)² ≈ 1,015.3, so:

```text
R² = 1 − 6.85 / 1,015.3 ≈ 0.993
```

The model explains about **99.3%** of the variation in scores.

| R² | Meaning |
|----|---------|
| 1 | Perfect fit: every point on the line |
| 0 | No better than predicting the mean |
| < 0 | Worse than predicting the mean (possible on test data, or for a bad model) |

For simple linear regression on the training data, R² equals the square of the correlation r between x and y.

### Caveats

- **R² never decreases when you add an attribute** to a least-squares model on its training data, even a useless random one. Compare models with **adjusted R²** or, better, with error on test data or cross-validation.
- A high R² doesn't prove the model is right (a straight line through curved data can still have a decent R²); look at the residuals.
- What counts as a "good" R² depends on the field: physics experiments routinely reach 0.99; human-behavior data often stops near 0.3.

---

## Reading Residuals

Plot each residual `eᵢ = yᵢ − ŷᵢ` against the prediction ŷᵢ (or against x):

```text
 Good: random scatter around 0      Curved pattern: relationship       Funnel: errors grow
                                    isn't linear                       with the prediction
 e │  ●    ●       ●                e │●                   ●           e │            ●
   │    ●     ●  ●                    │  ●               ●               │         ●    ●
 0 ┼──●───●────●──────              0 ┼─────●─────────●───            0 ┼─●──●──●────────
   │  ●    ●    ●   ●                 │        ●  ●  ●                   │      ●    ●
   │      ●    ●                      │                                  │          ●     ●
   └─────────────── ŷ                 └─────────────── ŷ                 └─────────────── ŷ
```

| Pattern | Diagnosis | Remedy |
|---------|-----------|--------|
| Random band around 0 | Model is adequate | — |
| Curve (U or arch) | Nonlinear relationship | Add x², log x, or interaction features |
| Funnel | Error size depends on the level | Transform the target (e.g., log y) |
| One point far from the rest | Outlier or high-influence point | Investigate it |

---

## Outliers and Influence

Least squares squares the errors, so a single far-off point can pull the whole line toward it.

**Example:** add one unusual student to the data: 4 hours of study and a score of **95**.

```text
Without the outlier:   ŷ = 46.24 + 4.40 x
With the outlier:      ŷ = 56.20 + 3.44 x      ← one record changed the slope by 22%
```

Points far from x̄ (high **leverage**) have the most pull. Options:

- Check whether the point is an error (Module 02) and fix or remove it.
- Report results with and without it.
- Use a robust method that penalizes large errors less, such as minimizing absolute errors (least absolute deviations) or the Huber loss.

---

## Evaluate on Held-Out Data

Everything in Module 08 applies to regression: training error is optimistic, so estimate RMSE or MAE on a test set or with cross-validation. A model with many features (or high-degree polynomial terms) can reach a tiny training RMSE and a large test RMSE: that's overfitting, measured in the target's units.

---

## Quick Reference

| Measure | Formula | Pick the |
|---------|---------|----------|
| SSE | `Σ(y−ŷ)²` | Lowest |
| MSE | `SSE/n` | Lowest |
| RMSE | `√MSE` | Lowest (in target units) |
| MAE | `Σ|y−ŷ|/n` | Lowest (robust) |
| R² | `1 − SSE/SST` | Highest (≤ 1) |

## Common Mistakes

- Reporting MSE in a sentence as though it were in the target's units (it's squared).
- Choosing between models by training-data R², which always favors more attributes.
- Skipping the residual plot and missing a curved relationship.
- Letting one high-leverage outlier define the slope.
- Calling R² = 0.6 "60% accurate"; it means 60% of the variance is explained.

---

> **Exercises:** [09 · Regression & Linear Models exercises](../02-exercises/09-regression-linear-models-exe.md)
>
> **Quiz:** [Module 09 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=09)
>
> **Project:** [09 · Linear Regression Lab](../04-projects/09-linear-regression-lab/README.md)

---

⬅️ Previous: [09-02: Gradient Descent](09-02-gradient-descent.md)  
➡️ Next: [09-04: Linear Discriminants & the Perceptron](09-04-linear-discriminants-and-perceptron.md)
