# 09-01: Simple & Multiple Linear Regression

So far every model has predicted a **category**. Regression predicts a **number**: a price, a temperature, a demand forecast, a test score. Linear regression is the simplest and most widely used regression model, and it's also the foundation for the linear classifiers and neural networks later in this module and the next. This lesson covers the model, the least-squares criterion, the closed-form solution for one input, and the matrix solution for many.

---

## The Model

**Simple linear regression** (one input attribute):

```text
ŷ = w₀ + w₁ x
```

- **w₀** is the **intercept**: the predicted value when x = 0.
- **w₁** is the **slope**: how much ŷ changes when x increases by one unit.

**Multiple linear regression** (d input attributes):

```text
ŷ = w₀ + w₁ x₁ + w₂ x₂ + ... + w_d x_d
```

Each weight wⱼ is the change in ŷ per unit change in xⱼ, **holding the other attributes fixed**.

A model of this kind for computer performance might read `performance = −56 + 0.049·cycle_time + 0.015·min_memory + ... + 1.48·max_channels`: one learned weight per attribute.

---

## Least Squares

For each training record, the **residual** is the gap between the actual and predicted value, `eᵢ = yᵢ − ŷᵢ`. Linear regression chooses the weights that minimize the **sum of squared errors**:

```text
SSE = Σᵢ (yᵢ − ŷᵢ)² = Σᵢ (yᵢ − w₀ − w₁xᵢ)²
```

```text
  y │                 ●
    │            ●  ╱ ┆ e₅      the line minimizes the sum of the
    │          ● ╱ ●            squared vertical gaps (residuals)
    │        ┆╱                 between each point and the line
    │     ●╱ ┆ e₂
    │    ╱ ●
    │  ╱
    └──────────────────── x
```

Squaring makes every error positive, penalizes large errors heavily, and gives a smooth function with a unique minimum that calculus can find exactly.

---

## The Closed-Form Solution (One Input)

Setting the derivatives of SSE to zero gives:

```text
w₁ = Σ (xᵢ − x̄)(yᵢ − ȳ) / Σ (xᵢ − x̄)²
w₀ = ȳ − w₁ x̄
```

An equivalent "computing form" that works straight from column sums:

```text
Sxy = Σ xᵢyᵢ − (Σ xᵢ)(Σ yᵢ) / n
Sxx = Σ xᵢ²  − (Σ xᵢ)² / n
w₁  = Sxy / Sxx           w₀ = ȳ − w₁ x̄
```

The fitted line always passes through the point (x̄, ȳ).

### Worked example: hours studied vs. exam score

| Student | 1 | 2 | 3 | 4 | 5 | 6 |
|---------|---|---|---|---|---|---|
| Hours (x) | 2 | 3 | 5 | 7 | 9 | 10 |
| Score (y) | 55 | 60 | 68 | 77 | 84 | 92 |

```text
n = 6     Σx = 36     Σy = 436     Σxy = 2,845     Σx² = 268
x̄ = 6     ȳ = 72.667

Sxy = 2,845 − (36)(436)/6 = 2,845 − 2,616 = 229
Sxx = 268   − (36)²/6     = 268   − 216   = 52

w₁ = 229 / 52 ≈ 4.404
w₀ = 72.667 − 4.404 × 6 ≈ 46.24

ŷ = 46.24 + 4.40 x
```

Interpretation: each extra hour of study is associated with about **4.4 more points**, and the model predicts 46.2 for zero hours (an extrapolation; nobody in the data studied that little). For a student who studies 6 hours, ŷ = 46.24 + 4.404 × 6 ≈ **72.7**.

> [!NOTE]
> "Associated with", not "causes". Regression on observational data measures a relationship; it can't by itself show that studying more *causes* higher scores (motivated students may both study more and score higher).

---

## Many Inputs: The Matrix Form

Stack the records into a matrix **X** with a leading column of 1s (for the intercept), and the targets into a vector **y**:

```text
     ┌ 1  x₁₁  x₁₂ ... x₁d ┐         ┌ y₁ ┐         ┌ w₀ ┐
X =  │ 1  x₂₁  x₂₂ ... x₂d │    y =  │ y₂ │    w =  │ w₁ │      ŷ = X w
     │ ⋮                   │         │ ⋮  │         │ ⋮  │
     └ 1  xₙ₁  xₙ₂ ... xₙd ┘         └ yₙ ┘         └ w_d┘
```

The least-squares weights solve the **normal equations**:

```text
(XᵀX) w = Xᵀy      ⇒      w = (XᵀX)⁻¹ Xᵀy
```

This gives the exact optimum in one step. Its cost grows with the cube of the number of attributes (inverting a (d+1) × (d+1) matrix) and with the number of records (forming XᵀX), so for very large problems **gradient descent** ([09-02](09-02-gradient-descent.md)) is often faster.

> [!TIP]
> If one attribute is an exact linear combination of others (for example, all k one-hot columns plus the intercept), XᵀX can't be inverted. Drop one one-hot column or remove the redundant attribute ([03-02](03-02-discretization-and-encoding.md)).

---

## Assumptions and Limits

| Assumption / limit | What goes wrong otherwise |
|--------------------|---------------------------|
| The relationship is (roughly) **linear** | A straight line misses curves; add transformed features (x², log x) to model them |
| **Outliers** are rare | Squared errors let one extreme point drag the line (see [09-03](09-03-evaluating-regression.md)) |
| Inputs aren't highly **correlated** with each other | Individual weights become unstable and hard to interpret |
| The target is **numeric** | For a class label, use logistic regression ([09-05](09-05-logistic-regression.md)) |
| Predictions stay **within the data's range** | Extrapolation far outside it is unreliable |

Linear in the **weights** is what matters: `ŷ = w₀ + w₁x + w₂x²` is still linear regression (with x² as a second feature), and it fits a curve.

---

## Quick Reference

| Concept | Formula |
|---------|---------|
| Simple model | `ŷ = w₀ + w₁x` |
| Residual | `eᵢ = yᵢ − ŷᵢ` |
| SSE | `Σ (yᵢ − ŷᵢ)²` |
| Slope | `w₁ = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)² = Sxy/Sxx` |
| Intercept | `w₀ = ȳ − w₁x̄` |
| Normal equations | `w = (XᵀX)⁻¹Xᵀy` |

## Common Mistakes

- Using linear regression to predict a class label.
- Reading the slope as a causal effect.
- Forgetting the column of 1s for the intercept in the matrix form.
- Extrapolating far beyond the range of the training data.
- Interpreting one weight in a multiple regression without "holding the others fixed".

---

> **Exercises:** [09 · Regression & Linear Models exercises](../02-exercises/09-regression-linear-models-exe.md)
>
> **Quiz:** [Module 09 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=09)
>
> **Project:** [09 · Linear Regression Lab](../04-projects/09-linear-regression-lab/README.md)

---

⬅️ Previous: [08-04: Overfitting & Model Selection](08-04-overfitting-and-model-selection.md)  
➡️ Next: [09-02: Gradient Descent](09-02-gradient-descent.md)
