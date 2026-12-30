# 10-01: Neurons & Perceptrons

Artificial neural networks (ANNs) build complicated functions out of a very simple part: a unit that adds up weighted inputs and passes the result through an activation function. Wire enough of these units together and the network can recognize faces, transcribe speech, or translate languages. This lesson starts with the single unit: its loose biological inspiration, the threshold perceptron, the logic gates it can and can't compute, and the perceptron learning rule.

---

## The Biological Inspiration

```text
        dendrites                cell body (soma)             axon            synapses
   ──────╲                      ┌─────────────┐
   ───────●────────────────────►│  sum inputs │───────────────────────────►  to other
   ──────╱  receive signals      │  fire if    │   carries the output         neurons
            from other neurons   │  above a    │
                                 │  threshold  │
                                 └─────────────┘
```

| Biological neuron | Artificial neuron |
|-------------------|-------------------|
| Dendrites collect incoming signals | Inputs x₁, ..., x_d |
| Synapse strength | Weights w₁, ..., w_d |
| Soma sums the signals | Weighted sum `Σ wᵢxᵢ + b` |
| Fires if the sum passes a threshold | Activation function f |
| Axon carries the output onward | Output y = f(net) |

The analogy is loose. Real neurons are far more complex; what carried over is the idea of **many simple, connected units whose connection strengths are learned**.

An ANN is a set of nodes connected by **directed, weighted links**. Each weight says how strong a connection is (and whether it excites or inhibits). Learning means adjusting the weights.

---

## A Single Neuron

```text
 x₁ ──w₁──╲
 x₂ ──w₂───●──► net = w₁x₁ + w₂x₂ + ... + w_dx_d + b ──► f(net) ──► y
 ⋮        ╱
 x_d ─w_d╱        b = bias (= w₀ with a constant input x₀ = 1)
```

Two steps: a **weighted sum** (exactly the linear function of [09-04](09-04-linear-discriminants-and-perceptron.md)), then an **activation function** f.

---

## The Perceptron: A Threshold Unit

The original perceptron (Rosenblatt, 1958) uses a hard threshold (a "hard limiter", or sign function):

```text
Z = w₀ + w₁x₁ + ... + w_dx_d

y = +1   if Z ≥ θ
y = −1   otherwise
```

With the threshold θ folded into the bias (θ = 0), it's a linear classifier: +1 on one side of the hyperplane Z = 0, −1 on the other.

### Logic gates

Inputs are 0 or 1; output +1 means "true".

**AND** with w₁ = w₂ = 0.6, w₀ = −1:

| x₁ | x₂ | Z = −1 + 0.6x₁ + 0.6x₂ | y |
|----|----|------------------------|---|
| 0 | 0 | −1.0 | −1 |
| 0 | 1 | −0.4 | −1 |
| 1 | 0 | −0.4 | −1 |
| 1 | 1 | **+0.2** | **+1** |

**OR** with w₁ = w₂ = 1, w₀ = −0.5: Z is −0.5 for (0,0) and positive for every other input, so only (0, 0) gives −1.

### The XOR problem

XOR is true when exactly one input is 1:

```text
 x₂                                  No single straight line puts both +'s
 1 │  +            −                 on one side and both −'s on the other.
   │
 0 │  −            +
   └──────────────────── x₁
      0            1
```

Suppose a perceptron could do it. Then:

```text
(0,0) → −1:   w₀ < 0
(1,0) → +1:   w₀ + w₁ ≥ 0          ⇒  w₁ > 0  and  w₁ ≥ −w₀
(0,1) → +1:   w₀ + w₂ ≥ 0          ⇒  w₂ ≥ −w₀
(1,1) → −1:   w₀ + w₁ + w₂ < 0
Adding the middle two:  2w₀ + w₁ + w₂ ≥ 0  ⇒  w₀ + w₁ + w₂ ≥ −w₀ > 0   — contradicts the last line.
```

A single perceptron can only draw **one line**, so it can learn AND, OR, and NOT, but **not XOR**. This limitation, highlighted in the late 1960s, stalled neural network research for years. The fix is a **hidden layer**:

```text
 h₁ = step(x₁ + x₂ − 0.5)        (OR)
 h₂ = step(x₁ + x₂ − 1.5)        (AND)
 y  = step(h₁ − 2h₂ − 0.5)       (OR but not AND  =  XOR)

 x₁ ──╲  ╱── h₁ ──╲
       ╳          ●── y
 x₂ ──╱  ╲── h₂ ──╱
```

| x₁ | x₂ | h₁ (OR) | h₂ (AND) | y |
|----|----|---------|----------|---|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 1 | 1 | 0 |

The hidden units transform the inputs into a new space where the classes **are** linearly separable. That idea, learning useful intermediate representations, is the heart of neural networks.

---

## The Perceptron Learning Rule

Rosenblatt's rule updates the weights after each training record (online learning):

```text
wⱼ ← wⱼ + λ (y − ŷ) xⱼ          (for every weight, including w₀ with x₀ = 1)
```

- λ is the learning rate.
- If the prediction is right, `y − ŷ = 0`: **no change**.
- If y = +1 but ŷ = −1, the weights move **toward** x; if y = −1 but ŷ = +1, they move away.

### Worked example: learning OR

Targets ±1, λ = 0.5, start at w = (w₀, w₁, w₂) = (0, 0, 0), and predict +1 when Z ≥ 0.

```text
Epoch 1
  (0,0) y=−1: Z = 0  → ŷ=+1 ✗   w ← (0,0,0) + 0.5(−2)(1,0,0) = (−1, 0, 0)
  (0,1) y=+1: Z = −1 → ŷ=−1 ✗   w ← (−1,0,0) + 0.5(2)(1,0,1) = ( 0, 0, 1)
  (1,0) y=+1: Z = 0  → ŷ=+1 ✓
  (1,1) y=+1: Z = 1  → ŷ=+1 ✓
Epoch 2
  (0,0) y=−1: Z = 0  → ✗        w ← (−1, 0, 1)
  (0,1) y=+1: Z = 0  → ✓
  (1,0) y=+1: Z = −1 → ✗        w ← ( 0, 1, 1)
  (1,1) y=+1: Z = 2  → ✓
Epoch 3
  (0,0) y=−1: Z = 0  → ✗        w ← (−1, 1, 1)
  (0,1), (1,0), (1,1): Z = 0, 0, 1 → all ✓
Epoch 4: no errors → converged at w = (−1, 1, 1):  Z = −1 + x₁ + x₂
```

As with the batch version in [09-04](09-04-linear-discriminants-and-perceptron.md), the rule is guaranteed to converge when the data is linearly separable, and it never settles when it isn't (try it on XOR).

---

## Beyond the Hard Threshold

The step function has a flat slope everywhere (and none at the jump), so gradient descent can't tell which way to adjust the weights of hidden units. Modern networks use **smooth activations** instead, which makes multilayer learning possible ([10-02](10-02-multilayer-networks-and-backprop.md)):

| Activation | Formula | Range |
|------------|---------|-------|
| Step (perceptron) | `+1 if z ≥ 0 else −1` | {−1, +1} |
| Sigmoid | `1 / (1 + e^(−z))` | (0, 1) |
| tanh | `(e^z − e^(−z)) / (e^z + e^(−z))` | (−1, 1) |
| ReLU | `max(0, z)` | [0, ∞) |

A single neuron with a sigmoid activation and cross-entropy loss **is** logistic regression ([09-05](09-05-logistic-regression.md)).

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Artificial neuron | Weighted sum plus bias, then an activation function |
| Perceptron | Neuron with a hard threshold: output ±1 |
| Linearly separable | One hyperplane separates the classes |
| XOR | Not linearly separable: needs a hidden layer |
| Perceptron rule | `wⱼ ← wⱼ + λ(y − ŷ)xⱼ`; changes only on mistakes |

## Common Mistakes

- Thinking a single perceptron can learn any Boolean function; it can't learn XOR.
- Forgetting the bias, which forces the boundary through the origin.
- Updating weights when the prediction is already correct (the rule changes nothing then).
- Taking the brain analogy literally; ANNs are mathematical functions loosely inspired by neurons.

---

> **Exercises:** [10 · Neural Networks & Deep Learning exercises](../02-exercises/10-neural-networks-exe.md)
>
> **Quiz:** [Module 10 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=10)
>
> **Project:** [11 · Neural Network from Scratch](../04-projects/11-neural-network-from-scratch/README.md)

---

⬅️ Previous: [09-05: Logistic Regression](09-05-logistic-regression.md)  
➡️ Next: [10-02: Multilayer Networks & Backpropagation](10-02-multilayer-networks-and-backprop.md)
