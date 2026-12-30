# 09-04: Linear Discriminants & the Perceptron

Regression's weighted sum `w₀ + w₁x₁ + ... + w_dx_d` can also **classify**: compute it, and assign the record to one class if it's positive and the other if it's negative. That's a **linear discriminant function**, and its decision boundary is a straight line (or a flat plane in more dimensions). This lesson covers the geometry, the perceptron cost function and algorithm that learn such a boundary, and the least-squares alternative.

---

## The Discriminant Function

```text
y(x) = w₀ + w₁x₁ + w₂x₂ + ... + w_dx_d = w₀ + wᵀx

assign x to class 1  if y(x) > 0
assign x to class 2  if y(x) < 0
```

A common trick folds the **bias** w₀ into the weight vector: add a constant input x₀ = 1 to every record, so `y(x) = wᵀx̃` with `x̃ = (1, x₁, ..., x_d)` and `w = (w₀, w₁, ..., w_d)`. Formulas get shorter and nothing else changes.

### Worked example

w₀ = −6, w = (1, 2), so `y(x) = −6 + x₁ + 2x₂`.

```text
x = (2, 3):  y = −6 + 2 + 6  =  2 > 0  → class 1
x = (4, 0):  y = −6 + 4 + 0  = −2 < 0  → class 2
x = (2, 2):  y = −6 + 2 + 4  =  0      → on the boundary
```

---

## The Geometry

The **decision boundary** is where `y(x) = 0`. For d attributes it's a **hyperplane**: a point in 1-D, a line in 2-D, a plane in 3-D.

```text
 x₂ │                         boundary: −6 + x₁ + 2x₂ = 0  (i.e. x₂ = 3 − x₁/2)
  3 ●╲         class 1: y(x) > 0
    │  ╲   ● (2,3)                    w = (1, 2) points from the boundary
  2 │    ●(2,2)                        into the class-1 side, perpendicular
    │      ╲      ↗ w                  to the boundary
  1 │        ╲
    │  class 2 ╲
  0 └──────────●────●──────── x₁
               4   6
             (4,0)
```

Three facts:

1. **w is perpendicular** (normal) to the boundary and points toward class 1.
2. **w₀ shifts** the boundary away from the origin; its distance from the origin is `|w₀| / ‖w‖`.
3. The **signed distance** of a point from the boundary is `y(x) / ‖w‖`. For x = (2, 3): 2 / √(1² + 2²) = 2/√5 ≈ 0.894. So |y(x)| measures how confidently a point is classified.

The projection `(x · w) / ‖w‖` is the length of x measured along w; the boundary is the set of points whose projection equals `−w₀ / ‖w‖`.

---

## Learning the Weights: The Perceptron Cost

Many boundaries might separate the training data. The **perceptron criterion** measures how badly the current w misclassifies:

```text
J(w) = Σ over misclassified x of  δₓ · wᵀx

δₓ = −1  if x is in class 1 but wᵀx < 0   (should have been positive)
δₓ = +1  if x is in class 2 but wᵀx > 0   (should have been negative)
```

Each term δₓ·wᵀx is **positive** (a sign error times a wrong sign), so:

- J(w) ≥ 0, and it's proportional to the total distance of the misclassified points from the boundary.
- J(w) = 0 exactly when every training point is classified correctly.

### The perceptron algorithm

Gradient descent on J(w). Its gradient is `Σ δₓ x` over the misclassified points, so:

```text
w(t+1) = w(t) − ρₜ Σ over misclassified x of  δₓ · x
```

**ρₜ** is the learning rate. Intuitively: each misclassified class-1 point (δ = −1) **adds** x to w, pulling the boundary to put x on the positive side; each misclassified class-2 point **subtracts** x.

### Worked example

Class 1: (2, 2), (3, 1). Class 2: (0, 0), (1, −1). Augmented vectors x̃ = (1, x₁, x₂); start at w = (0, 0, 0) with ρ = 1, and count a point on the boundary (wᵀx = 0) as misclassified.

```text
Iteration 1:  w = (0, 0, 0): every wᵀx = 0 → all four misclassified
   Σ δₓ x̃ = −(1,2,2) − (1,3,1) + (1,0,0) + (1,1,−1) = (0, −4, −4)
   w ← (0,0,0) − (0,−4,−4) = (0, 4, 4)

Iteration 2:  w = (0, 4, 4)
   class 1:  (2,2) → 16 > 0 ✓    (3,1) → 16 > 0 ✓
   class 2:  (0,0) → 0  ✗        (1,−1) → 0  ✗   (on the boundary)
   Σ δₓ x̃ = (1,0,0) + (1,1,−1) = (2, 1, −1)
   w ← (0,4,4) − (2,1,−1) = (−2, 3, 5)

Iteration 3:  w = (−2, 3, 5)
   class 1:  (2,2) → 14 ✓   (3,1) → 12 ✓
   class 2:  (0,0) → −2 ✓   (1,−1) → −4 ✓      → J(w) = 0: done
Boundary: −2 + 3x₁ + 5x₂ = 0
```

### Convergence

- **Perceptron convergence theorem:** if the classes are **linearly separable**, the algorithm reaches a separating boundary in a finite number of steps.
- If they're **not** separable, it never stops changing; the boundary keeps jumping. (XOR is the classic case: [10-01](10-01-neurons-and-perceptrons.md).)
- It stops at the **first** separating boundary it finds, not necessarily a good one (it may pass very close to some points).

---

## Least-Squares Classification

Another way to get a linear boundary: treat classification as regression. Set targets **y = +1** for class 1 and **y = −1** for class 2, and minimize the sum of squared errors:

```text
J(w) = Σᵢ (yᵢ − wᵀxᵢ)²      ⇒      ŵ = (Σᵢ xᵢxᵢᵀ)⁻¹ Σᵢ xᵢyᵢ   (= (XᵀX)⁻¹Xᵀy)
```

| | Perceptron | Least squares |
|---|---|---|
| **Solution** | Iterative | One-step closed form |
| **Non-separable data** | Never converges | Always gives an answer |
| **Weakness** | Stops at an arbitrary separating line | Points far on the correct side still count as "errors", which can drag the boundary |

### More than two classes

Train one linear function per class (target 1 for that class, 0 or −1 for the rest) and assign a record to the class whose function gives the **largest** output. Each class gets its own w; the regions are convex.

---

## Quick Reference

| Concept | Formula / meaning |
|---------|-------------------|
| Linear discriminant | `y(x) = w₀ + wᵀx`; class 1 if > 0, class 2 if < 0 |
| Decision boundary | `y(x) = 0`: a hyperplane |
| Weight vector | Perpendicular to the boundary, points to class 1 |
| Signed distance | `y(x) / ‖w‖` |
| Perceptron cost | `J(w) = Σ_misclassified δₓ wᵀx ≥ 0` |
| Perceptron update | `w ← w − ρ Σ_misclassified δₓ x` |
| Least squares | `ŵ = (XᵀX)⁻¹Xᵀy` with targets ±1 |

## Common Mistakes

- Forgetting the bias term (or the constant input x₀ = 1), which forces the boundary through the origin.
- Getting the sign of δₓ backwards, which pushes the boundary the wrong way.
- Expecting the perceptron to converge on data that isn't linearly separable.
- Thinking w lies **along** the boundary; it's perpendicular to it.
- Using raw |y(x)| as a distance without dividing by ‖w‖.

---

> **Exercises:** [09 · Regression & Linear Models exercises](../02-exercises/09-regression-linear-models-exe.md)
>
> **Quiz:** [Module 09 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=09)
>
> **Project:** [10 · Perceptron & Logistic Regression](../04-projects/10-perceptron-and-logistic-regression/README.md)

---

⬅️ Previous: [09-03: Evaluating Regression](09-03-evaluating-regression.md)  
➡️ Next: [09-05: Logistic Regression](09-05-logistic-regression.md)
