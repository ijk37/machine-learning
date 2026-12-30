# 09-05: Logistic Regression

The perceptron says *which side* of the line a record falls on; it doesn't say how likely the record is to belong to each class. **Logistic regression** keeps the linear boundary but passes the weighted sum through an S-shaped function that turns it into a **probability**. Despite its name it's a classifier, and it's the standard first model for any yes/no outcome: default or repay, sick or healthy, click or ignore. This lesson covers the sigmoid, the decision boundary, maximum-likelihood training with cross-entropy, and how to read the weights.

---

## From a Score to a Probability

Start with the same linear score as before:

```text
t = w₀ + w₁x₁ + ... + w_kx_k
```

t can be any real number, but a probability must lie between 0 and 1. The **logistic (sigmoid) function** squeezes it:

```text
σ(t) = 1 / (1 + e^(−t))          P(class 1 | x) = σ(t)
```

```text
 σ(t)
 1.0 ┤                          ●●●●●●●     approaches 1 as t → +∞
     │                     ●●●
 0.5 ┤ - - - - - - - - - ●  - - - - - - -   σ(0) = 0.5
     │              ●●●
 0.0 ┤●●●●●●●●●●●●                          approaches 0 as t → −∞
     └─────────────────┼───────────────── t
                       0
```

Properties of σ:

- S-shaped, with horizontal asymptotes at 0 and 1.
- σ(0) = 0.5; it's symmetric: σ(−t) = 1 − σ(t).
- Its derivative has a neat form: σ′(t) = σ(t)(1 − σ(t)), which makes training easy (and reappears in neural networks, [10-02](10-02-multilayer-networks-and-backprop.md)).

---

## The Decision Boundary Is Still Linear

Predict class 1 when P(class 1 | x) ≥ 0.5. Because σ(t) ≥ 0.5 exactly when t ≥ 0:

```text
σ(t) ≥ 0.5   ⇔   t ≥ 0   ⇔   w₀ + w₁x₁ + ... + w_kx_k ≥ 0
```

The boundary is the same kind of hyperplane as a linear discriminant ([09-04](09-04-linear-discriminants-and-perceptron.md)); logistic regression adds **graded confidence** on either side of it.

### Worked example: one input

w₀ = −4, w₁ = 0.8 (say x is hours of practice and class 1 is "passes the test").

```text
Boundary:  −4 + 0.8x = 0   ⇒   x = 5 hours      (P = 0.5 exactly)

x = 7:  t = −4 + 5.6 = 1.6    P(pass) = 1 / (1 + e^(−1.6)) ≈ 0.832
x = 3:  t = −4 + 2.4 = −1.6   P(pass) = 1 / (1 + e^(1.6))  ≈ 0.168
x = 5:  t = 0                 P(pass) = 0.5
```

In general, for one input the 50% point sits at x = −w₀ / w₁.

---

## Reading the Weights: Odds

Rearranging σ gives the **log-odds** (logit):

```text
odds = P / (1 − P)         log(odds) = t = w₀ + w₁x₁ + ... + w_kx_k
```

So logistic regression is a **linear model of the log-odds**. Increasing xⱼ by one unit adds wⱼ to the log-odds, which **multiplies the odds by e^(wⱼ)**.

With w₁ = 0.8, each extra hour multiplies the odds of passing by e^0.8 ≈ 2.23. That's the standard way weights are reported in medicine and the social sciences ("each year of smoking multiplies the odds by...").

---

## Training: Maximum Likelihood and Cross-Entropy

There's no closed-form solution. Instead, choose the weights that make the observed labels **most probable**: **maximum likelihood**. Let pᵢ = σ(tᵢ) be the predicted probability of class 1 for record i, and yᵢ ∈ {0, 1} its true label. The likelihood of the data is `Π pᵢ^yᵢ (1 − pᵢ)^(1−yᵢ)`. Maximizing it is the same as minimizing the **negative log-likelihood**, also called the **cross-entropy loss**:

```text
J(w) = −(1/n) Σᵢ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
```

How it scores a single record:

```text
true y = 1, predicted p = 0.832:   loss = −ln(0.832) ≈ 0.18    (confident and right: small)
true y = 0, predicted p = 0.832:   loss = −ln(0.168) ≈ 1.78    (confident and wrong: large)
true y = 1, predicted p = 0.01:    loss = −ln(0.01)  ≈ 4.61    (very confident and wrong: huge)
```

Cross-entropy punishes confident mistakes hard, which pushes the model toward well-calibrated probabilities.

### The gradient

The cross-entropy of a logistic model has a remarkably simple gradient:

```text
∂J/∂wⱼ = (1/n) Σᵢ (pᵢ − yᵢ) xᵢⱼ          (with xᵢ₀ = 1 for the bias)
```

It's "prediction minus truth, times the input", the same form as linear regression's gradient. Train with gradient descent ([09-02](09-02-gradient-descent.md)), or with **iteratively re-weighted least squares (IRLS)**, a Newton's-method approach that typically converges in a handful of iterations. The loss is convex, so there's a single best solution.

> [!NOTE]
> If the classes are perfectly separable, the weights grow without limit (making the sigmoid ever steeper). Regularization, a penalty on large weights, keeps them finite and usually improves generalization.

---

## More Than Two Classes

| Approach | How |
|----------|-----|
| **One-vs-rest** | Train one logistic model per class (that class vs. all others); predict the class with the highest probability |
| **Softmax (multinomial) regression** | One linear score per class, `t_c`; probabilities `P(c | x) = e^(t_c) / Σₖ e^(t_k)`; trained with the multi-class cross-entropy |

Softmax is also the standard output layer of classification neural networks ([10-02](10-02-multilayer-networks-and-backprop.md)).

---

## Linear vs. Logistic Regression

| | Linear regression | Logistic regression |
|---|---|---|
| **Target** | A number | A class (0/1) |
| **Output** | `w₀ + wᵀx`, any real value | `σ(w₀ + wᵀx)`, a probability in (0, 1) |
| **Loss** | Squared error | Cross-entropy (negative log-likelihood) |
| **Training** | Closed form or gradient descent | Gradient descent or IRLS |
| **Boundary** | — | Linear (a hyperplane) |

---

## Quick Reference

| Concept | Formula |
|---------|---------|
| Sigmoid | `σ(t) = 1/(1 + e^(−t))` |
| Probability | `P(1 | x) = σ(w₀ + wᵀx)` |
| Boundary | `w₀ + wᵀx = 0` (P = 0.5) |
| Log-odds | `log(P/(1−P)) = w₀ + wᵀx` |
| Odds ratio per unit | `e^(wⱼ)` |
| Cross-entropy | `−(1/n)Σ[y log p + (1−y) log(1−p)]` |
| Gradient | `(1/n)Σ (p − y) x` |
| Softmax | `e^(t_c) / Σ e^(t_k)` |

## Common Mistakes

- Calling logistic regression a regression method; it classifies.
- Reading a weight as a change in probability (it's a change in **log-odds**; the change in probability depends on where you start).
- Training with squared error instead of cross-entropy (it makes the loss non-convex and learning slow).
- Assuming the boundary is curved because the sigmoid is curved; the boundary is linear.
- Forgetting to scale inputs before gradient-descent training.

---

> **Exercises:** [09 · Regression & Linear Models exercises](../02-exercises/09-regression-linear-models-exe.md)
>
> **Quiz:** [Module 09 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=09)
>
> **Project:** [10 · Perceptron & Logistic Regression](../04-projects/10-perceptron-and-logistic-regression/README.md)

---

⬅️ Previous: [09-04: Linear Discriminants & the Perceptron](09-04-linear-discriminants-and-perceptron.md)  
➡️ Next: [10-01: Neurons & Perceptrons](10-01-neurons-and-perceptrons.md)
