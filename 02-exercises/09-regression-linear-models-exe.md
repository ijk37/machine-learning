# 09 · Exercises: Regression & Linear Models

> **Notes reference:** [09-01](../01-notes/09-01-linear-regression.md) · [09-02](../01-notes/09-02-gradient-descent.md) · [09-03](../01-notes/09-03-evaluating-regression.md) · [09-04](../01-notes/09-04-linear-discriminants-and-perceptron.md) · [09-05](../01-notes/09-05-logistic-regression.md)
>
> **Quiz:** [Module 09 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=09)

---

## Q1: Least squares by hand

A shop records its monthly advertising spend x (thousands of dollars) and sales y (thousands of units):

| x | 1 | 2 | 4 | 5 | 8 |
|---|---|---|---|---|---|
| y | 4 | 6 | 7 | 10 | 13 |

1. Fit ŷ = w₀ + w₁x by least squares.
2. Predict sales for a spend of 6, and interpret w₁.

**Solution**

```text
1. x̄ = 20/5 = 4      ȳ = 40/5 = 8

   x − x̄:   −3   −2    0    1    4
   y − ȳ:   −4   −2   −1    2    5

   Sxy = 12 + 4 + 0 + 2 + 20 = 38
   Sxx =  9 + 4 + 0 + 1 + 16 = 30

   w₁ = Sxy / Sxx = 38 / 30 ≈ 1.267
   w₀ = ȳ − w₁x̄  = 8 − 1.267 × 4 ≈ 2.933

2. ŷ(6) = 2.933 + 1.267 × 6 ≈ 10.53 thousand units
```

Each extra $1,000 of advertising is associated with about **1,267 more units** sold. That's an association within the observed range (spend from 1 to 8), not proof that advertising causes the sales.

---

## Q2: How good is the fit?

For the line from Q1, compute the residuals, SSE, MSE, RMSE, MAE, and R².

**Solution**

```text
x     y     ŷ        residual y − ŷ
1     4     4.200    −0.200
2     6     5.467     0.533
4     7     8.000    −1.000
5    10     9.267     0.733
8    13    13.067    −0.067

SSE  = 0.040 + 0.284 + 1.000 + 0.538 + 0.004 ≈ 1.867
MSE  = 1.867 / 5 ≈ 0.373
RMSE = √0.373   ≈ 0.611
MAE  = (0.200 + 0.533 + 1.000 + 0.733 + 0.067) / 5 ≈ 0.507
SST  = Σ(y − ȳ)² = 16 + 4 + 1 + 4 + 25 = 50
R²   = 1 − SSE/SST = 1 − 1.867/50 ≈ 0.963
```

The line explains about 96% of the variation in sales, and a typical prediction is off by about 0.6 thousand units. The residuals sum to zero, as they always do for a least-squares line with an intercept.

---

## Q3: Gradient descent and the learning rate

Minimize **Q(w) = (w + 2)²**, starting from w⁽⁰⁾ = 2.

1. Write the update rule.
2. Take four steps with γ = 0.25.
3. Repeat with γ = 1.0 and γ = 1.25. Describe what happens.

**Solution**

```text
1. Q′(w) = 2(w + 2)        w ← w − γ · 2(w + 2)

2. γ = 0.25:   2 → 0 → −1 → −1.5 → −1.75        (distance to −2 halves each step)

3. γ = 1.0:    2 → −6 → 2 → −6 → 2               (bounces between the two sides forever)
   γ = 1.25:   2 → −8 → 7 → −15.5 → 18.25        (diverges: the distance grows 1.5× per step)
```

Each step multiplies the distance to the minimum (w + 2) by (1 − 2γ). That factor is 0.5 for γ = 0.25 (steady convergence), −1 for γ = 1 (oscillation), and −1.5 for γ = 1.25 (divergence). A rising cost curve is the signal to lower γ.

---

## Q4: One step of batch gradient descent

Fit ŷ = w₀ + w₁x to the points (1, 3), (2, 5), (3, 7) by minimizing MSE. Start at w₀ = w₁ = 0 with γ = 0.1 and use the updates

```text
w₀ ← w₀ + γ · (2/n) Σ (yᵢ − ŷᵢ)
w₁ ← w₁ + γ · (2/n) Σ (yᵢ − ŷᵢ) xᵢ
```

1. Take one step. What are the new weights?
2. Compare the MSE before and after.

**Solution**

```text
1. All predictions start at 0, so the residuals are just y: 3, 5, 7
   Σ (y − ŷ)     = 15
   Σ (y − ŷ) x   = 3 + 10 + 21 = 34
   w₀ = 0 + 0.1 × (2/3) × 15 = 1.000
   w₁ = 0 + 0.1 × (2/3) × 34 ≈ 2.267

2. MSE before: (9 + 25 + 49) / 3 ≈ 27.67
   After:  ŷ = 3.267, 5.533, 7.800   residuals −0.267, −0.533, −0.800
           MSE = (0.071 + 0.284 + 0.640) / 3 ≈ 0.332
```

One step cuts the MSE by a factor of more than 80. The data lie exactly on y = 1 + 2x, and a second step reaches (0.893, 2.018) with MSE ≈ 0.005. The steps keep shrinking as the slope of the cost flattens near the minimum.

---

## Q5: A linear discriminant

A linear discriminant is y(x) = −6 + 3x₁ − 4x₂: class 1 when y(x) > 0, class 2 when y(x) < 0.

1. Classify (4, 1), (2, 1), and (6, 3).
2. Compute the signed distance of each point from the boundary.
3. How far is the boundary from the origin?

**Solution**

```text
‖w‖ = √(3² + (−4)²) = 5

1. y(4, 1) = −6 + 12 − 4  =  2    → class 1
   y(2, 1) = −6 + 6 − 4   = −4    → class 2
   y(6, 3) = −6 + 18 − 12 =  0    → on the boundary

2. Signed distance = y(x) / ‖w‖:   (4, 1) → 0.4    (2, 1) → −0.8    (6, 3) → 0

3. |w₀| / ‖w‖ = 6 / 5 = 1.2
```

(2, 1) has the larger score in magnitude and is twice as far from the boundary as (4, 1), so it's classified with more confidence. Dividing by ‖w‖ is what turns a score into a distance. Doubling every weight doubles y(x) without moving the boundary at all.

---

## Q6: The perceptron algorithm

Class 1: (2, 1), (1, 3). Class 2: (0, 0), (−1, 1). Use augmented vectors x̃ = (1, x₁, x₂), start at **w = (−1, 1, −1)** with ρ = 1, and count a point on the boundary as misclassified. Run the batch perceptron until every point is correct.

**Solution**

```text
Iteration 1:  w = (−1, 1, −1)
   class 1:  (2, 1) → −1 + 2 − 1 = 0   ✗      (1, 3) → −1 + 1 − 3 = −3  ✗
   class 2:  (0, 0) → −1  ✓                    (−1, 1) → −1 − 1 − 1 = −3 ✓
   Σ δₓ x̃ = −(1, 2, 1) − (1, 1, 3) = (−2, −3, −4)
   w ← (−1, 1, −1) − (−2, −3, −4) = (1, 4, 3)

Iteration 2:  w = (1, 4, 3)
   class 1:  (2, 1) → 12  ✓                    (1, 3) → 14  ✓
   class 2:  (0, 0) → 1   ✗                    (−1, 1) → 1 − 4 + 3 = 0  ✗
   Σ δₓ x̃ = (1, 0, 0) + (1, −1, 1) = (2, −1, 1)
   w ← (1, 4, 3) − (2, −1, 1) = (−1, 5, 2)

Iteration 3:  w = (−1, 5, 2)
   class 1:  (2, 1) → 11  ✓                    (1, 3) → 10  ✓
   class 2:  (0, 0) → −1  ✓                    (−1, 1) → −1 − 5 + 2 = −4  ✓   → J(w) = 0, done

Boundary: −1 + 5x₁ + 2x₂ = 0
```

Misclassified class-1 points are **added** to w and misclassified class-2 points are **subtracted**. Because these classes are linearly separable, the algorithm is guaranteed to stop, but it stops at the first separating line it finds, not the best one.

---

## Q7: Logistic regression

A model of passing an exam uses hours of study (x₁) and practice tests taken (x₂):

```text
t = −5 + 0.6 x₁ + 1.1 x₂          P(pass) = σ(t) = 1 / (1 + e^(−t))
```

1. Compute P(pass) for a student with 4 hours and 1 practice test, and for one with 6 hours and 2 practice tests.
2. With 2 practice tests, how many hours put a student on the decision boundary?
3. Interpret the weights as odds ratios.

**Solution**

```text
1. (4 h, 1 test):  t = −5 + 2.4 + 1.1 = −1.5    P = 1 / (1 + e^1.5)  ≈ 0.182
   (6 h, 2 tests): t = −5 + 3.6 + 2.2 =  0.8    P = 1 / (1 + e^−0.8) ≈ 0.690

2. Boundary at t = 0:  −5 + 0.6 x₁ + 2.2 = 0  ⇒  x₁ = 2.8 / 0.6 ≈ 4.67 hours

3. Each extra hour multiplies the odds of passing by e^0.6 ≈ 1.82
   Each extra practice test multiplies them by e^1.1 ≈ 3.00
```

Check with the second student: odds = 0.690 / 0.310 ≈ 2.23 = e^0.8. A weight is a change in **log-odds**, not in probability. The same extra hour moves P by different amounts depending on where the student starts.

---

## Q8: Cross-entropy loss

Compute the cross-entropy loss (natural log) of each prediction and the average:

| Case | True class y | Predicted P(y = 1) |
|------|--------------|--------------------|
| a | 1 | 0.90 |
| b | 1 | 0.40 |
| c | 0 | 0.20 |
| d | 0 | 0.95 |

**Solution**

```text
loss = −ln(p)       if y = 1
loss = −ln(1 − p)   if y = 0

a: −ln 0.90 ≈ 0.105        b: −ln 0.40 ≈ 0.916
c: −ln 0.80 ≈ 0.223        d: −ln 0.05 ≈ 2.996

Average = (0.105 + 0.916 + 0.223 + 2.996) / 4 ≈ 1.06
```

Case d, a **confident mistake**, contributes over 70% of the total. Squared error would charge it only (0.95)² ≈ 0.90. Cross-entropy grows without limit as a wrong prediction approaches certainty, which pushes logistic regression and neural networks away from overconfident errors.

---

## Q9: Concepts

Answer briefly.

1. Why not fit ordinary linear regression to 0/1 class labels and threshold at 0.5?
2. Give two advantages of logistic regression over the perceptron.
3. A model scores R² = −0.2 on a test set. Is that possible, and what does it mean?

**Solution**

| # | Answer |
|---|--------|
| 1 | Its predictions aren't probabilities (they can fall below 0 or above 1), and correctly classified points far from the boundary still pull the line toward them, shifting the boundary for no good reason. |
| 2 | It outputs **probabilities**, not just labels, and it converges to a sensible answer even when the classes aren't linearly separable (the perceptron never settles). |
| 3 | **Yes.** R² compares the model with always predicting the mean. A negative value on new data means the model does **worse than the mean**, a classic sign of overfitting or a mismatch between training and test data. |

---

⬅️ Previous: [08 · Exercises: Evaluation & Overfitting](08-evaluation-exe.md)  
➡️ Next: [10 · Exercises: Neural Networks & Deep Learning](10-neural-networks-exe.md)
