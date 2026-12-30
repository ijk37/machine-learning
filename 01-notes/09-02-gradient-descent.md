# 09-02: Gradient Descent

Linear regression has an exact formula, but most models don't: logistic regression, neural networks, and almost everything in deep learning are trained by repeatedly nudging their parameters downhill on an error surface. That procedure, **gradient descent**, is the single most important optimization algorithm in machine learning. This lesson builds the intuition, works through it by hand, shows what the learning rate does, and applies it to linear regression.

---

## The Idea: Walk Downhill

You want the parameters β that minimize a cost function Q(β) (for regression, the mean squared error). The **gradient** ∇Q(β) points in the direction of steepest **increase**, so step the opposite way:

```text
start with an initial β (often random or all zeros)
repeat until the change is tiny (or for a fixed number of steps):
    β ← β − γ · ∇Q(β)
```

**γ** (gamma, also written η or λ) is the **learning rate**: the step size.

```text
 Q(β)
   │ ●                               start here
   │   ╲
   │    ●  ← step 1: move against the slope
   │     ╲
   │      ●  ← steps shrink as the slope flattens
   │       ╲__●__●__●                minimum: gradient = 0
   └──────────────────────── β
```

Near the minimum the slope approaches zero, so the steps naturally get smaller even with a fixed γ.

---

## Worked Example in One Dimension

Minimize **Q(w) = (w − 3)²**. Its derivative is **Q′(w) = 2(w − 3)**, and the minimum is obviously at w = 3. Start at w⁽⁰⁾ = 0 with γ = 0.1:

```text
w⁽¹⁾ = 0     − 0.1 × 2(0     − 3) = 0     + 0.6   = 0.600
w⁽²⁾ = 0.6   − 0.1 × 2(0.6   − 3) = 0.6   + 0.48  = 1.080
w⁽³⁾ = 1.08  − 0.1 × 2(1.08  − 3) = 1.08  + 0.384 = 1.464
w⁽⁴⁾ = 1.464 − 0.1 × 2(1.464 − 3)                  ≈ 1.771
w⁽⁵⁾                                               ≈ 2.017   ... → 3
```

Each step closes 20% of the remaining gap to the minimum.

---

## The Learning Rate Matters

Same function, same starting point, different γ:

| γ | First steps | Behavior |
|---|-------------|----------|
| 0.1 | 0 → 0.6 → 1.08 → 1.46 → 1.77 → 2.02 | **Steady** convergence |
| 0.5 | 0 → 3.0 → 3.0 | Lands exactly on the minimum (lucky: matches this function's curvature) |
| 1.0 | 0 → 6 → 0 → 6 → 0 | **Oscillates** forever, never converging |
| 1.1 | 0 → 6.6 → −1.32 → 8.18 → −3.22 → 10.47 | **Diverges**: each step overshoots further |

```text
  γ too small               γ about right            γ too large
  ●●●●●●●●●●●●→ min          ●  ●  ● ●●→ min          ●       ●
  (slow, many steps)        (fast, stable)              ╲     ╱  ╲     ╱
                                                         ●   ●    ...  (bouncing, growing)
```

- **Too small:** converges, but takes a very long time.
- **Too large:** overshoots the minimum, oscillates, or **diverges** (the cost grows instead of shrinking).
- In practice, try values spaced by factors of about 3 or 10 (0.001, 0.003, 0.01, 0.03, ...) and watch the cost curve.

---

## Gradient Descent for Linear Regression

With the mean squared error over n records, `Q(w₀, w₁) = (1/n) Σ (yᵢ − w₀ − w₁xᵢ)²`, the partial derivatives are:

```text
∂Q/∂w₀ = −(2/n) Σ (yᵢ − ŷᵢ)
∂Q/∂w₁ = −(2/n) Σ (yᵢ − ŷᵢ) xᵢ
```

so each update moves the weights in proportion to the current errors:

```text
w₀ ← w₀ + γ · (2/n) Σ (yᵢ − ŷᵢ)
w₁ ← w₁ + γ · (2/n) Σ (yᵢ − ŷᵢ) xᵢ
```

For many inputs, in matrix form: `∇Q(w) = −(2/n) Xᵀ(y − Xw)`, and `w ← w − γ ∇Q(w)`.

Because the MSE of a linear model is a smooth bowl with a **single** minimum (it's convex), gradient descent with a suitable γ always reaches the same answer as the normal equations.

### Scale your features

If one attribute ranges over thousands and another over tenths, the error bowl is a long, narrow valley. Gradient descent zig-zags across it and crawls along it. **Standardizing** the inputs ([03-03](03-03-normalization-and-transformation.md)) makes the bowl rounder, so convergence is much faster and one learning rate suits every weight. [Project 09](../04-projects/09-linear-regression-lab/README.md) measures the difference.

---

## Closed Form vs. Gradient Descent

| | Normal equations | Gradient descent |
|---|---|---|
| **Result** | Exact optimum in one step | Approximate; improves with iterations |
| **Cost** | Matrix inversion grows with the cube of the number of attributes | Each step is cheap; many steps |
| **Large data** | Slow or memory-heavy | Scales well, especially with mini-batches |
| **Hyperparameters** | None | Learning rate, number of iterations |
| **Works for other models?** | Only least-squares linear regression | Almost anything differentiable: logistic regression, neural networks |

---

## Variants: How Much Data per Step

| Variant | Gradient computed from | Character |
|---------|------------------------|-----------|
| **Batch** gradient descent | All n records | Smooth, accurate steps; slow per step on big data |
| **Stochastic** gradient descent (SGD) | **One** record | Very cheap, noisy steps; the noise helps explore, but convergence is jittery |
| **Mini-batch** gradient descent | A small random batch (e.g., 32 records) | The standard compromise; makes good use of GPUs |

An **epoch** is one full pass through the training data. [10-04](10-04-deep-learning.md) returns to SGD and mini-batches for deep networks.

---

## Quick Reference

| Concept | Formula / meaning |
|---------|-------------------|
| Update rule | `β ← β − γ ∇Q(β)` |
| Learning rate γ | Step size: too small = slow, too large = diverges |
| MSE gradients | `∂Q/∂w₀ = −(2/n)Σ(y−ŷ)`, `∂Q/∂w₁ = −(2/n)Σ(y−ŷ)x` |
| Convex cost | Single minimum: gradient descent finds it |
| Epoch | One pass through all training records |
| Batch / SGD / mini-batch | All records / one record / a small batch per step |

## Common Mistakes

- Moving **with** the gradient instead of against it (that climbs the hill).
- Choosing a learning rate without watching the cost curve; a rising cost means γ is too large.
- Running gradient descent on unscaled features.
- Stopping after a fixed number of steps without checking that the cost has leveled off.
- Expecting gradient descent to find the global minimum of a non-convex function (neural networks): it finds a good local one.

---

> **Exercises:** [09 · Regression & Linear Models exercises](../02-exercises/09-regression-linear-models-exe.md)
>
> **Quiz:** [Module 09 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=09)
>
> **Project:** [09 · Linear Regression Lab](../04-projects/09-linear-regression-lab/README.md)

---

⬅️ Previous: [09-01: Simple & Multiple Linear Regression](09-01-linear-regression.md)  
➡️ Next: [09-03: Evaluating Regression](09-03-evaluating-regression.md)
