# 10-02: Multilayer Networks & Backpropagation

One hidden layer was enough to solve XOR. Add layers and units, replace the hard threshold with smooth activations, and the resulting **multilayer perceptron** (MLP) can approximate essentially any function. The remaining question is how to train all those weights. The answer is **backpropagation**: the chain rule applied layer by layer, from the output back to the input. This lesson covers the architecture, counting parameters, the forward pass, loss functions, and a full backpropagation step with numbers.

---

## Architecture

```text
  input layer        hidden layer(s)          output layer
   (d inputs)        (activation f)           (activation g)

   x₁ ●───────────────► ● h₁ ─────────────────► ● y₁
        ╲╲          ╱╱    ╲╲              ╱╱
   x₂ ●───────────────► ● h₂ ─────────────────► ● y₂
        ╱╱          ╲╲    ╱╱              ╲╲
   x₃ ●───────────────► ● h₃
                         ● h₄
   every unit in one layer connects to every unit in the next ("fully connected")
```

- **Input layer:** one node per input attribute; it just passes values on (no weights, no activation, and it's usually **not counted** as a layer of neurons).
- **Hidden layers:** compute intermediate features; their values aren't observed in the data.
- **Output layer:** produces the prediction.
- Signals flow only forward: a **feed-forward** network.

For one hidden layer, in matrix form:

```text
h = f(W₁ x + b₁)          W₁: (hidden × inputs)   b₁: one bias per hidden unit
y = g(W₂ h + b₂)          W₂: (outputs × hidden)  b₂: one bias per output unit
```

---

## Counting Parameters

Each connection has a weight; each non-input neuron has a bias.

**Example: 4 inputs, 5 hidden units, 3 outputs**

```text
Neurons:  5 + 3 = 8                       (inputs aren't counted)
Weights:  4×5 + 5×3 = 20 + 15 = 35
Biases:   5 + 3 = 8
Total learnable parameters = 35 + 8 = 43
```

**Example: 10 inputs → 16 → 8 → 1 output**

```text
Weights: 10×16 + 16×8 + 8×1 = 160 + 128 + 8 = 296
Biases:  16 + 8 + 1 = 25
Total = 321
```

> [!TIP]
> Weights between two layers = (units in one) × (units in the other). Biases = number of hidden and output units.

---

## Activation Functions

Without nonlinear activations, stacking layers is pointless: a linear function of a linear function is still linear, so a deep linear network can only draw straight boundaries.

| Activation | Formula | Range | Used for |
|------------|---------|-------|----------|
| **Sigmoid** | `σ(u) = 1/(1 + e^(−u))` | (0, 1) | Binary outputs; historical hidden layers (rarely now) |
| **tanh** | `tanh(u)` | (−1, 1) | Hidden layers (zero-centered) |
| **ReLU** | `max(0, u)` | [0, ∞) | The default for hidden layers, especially in vision |
| **Softmax** | `e^(u_c) / Σₖ e^(u_k)` | (0, 1), sums to 1 | Multi-class output layers |
| **Linear** | `u` | any | Regression outputs |

**Softmax example:** output scores (2.0, 1.0, 0.1) become probabilities (0.659, 0.242, 0.099).

Sigmoid and tanh saturate (their slope approaches zero) for large |u|, which slows learning in deep networks. ReLU doesn't saturate for positive inputs, which is one reason deep learning became practical ([10-04](10-04-deep-learning.md)).

---

## Loss Functions

| Task | Output layer | Loss |
|------|--------------|------|
| Regression | Linear | Squared error `½(y − y*)²` |
| Binary classification | One sigmoid unit | Binary cross-entropy `−[y* log y + (1 − y*) log(1 − y)]` |
| Multi-class | Softmax | Categorical cross-entropy `−Σ_c y*_c log y_c` |

Here y is the network's output and y* the true target. Training minimizes the average loss over the training records by gradient descent: `w ← w − λ ∂J/∂w`.

---

## Backpropagation

Gradient descent needs ∂J/∂w for **every** weight, including weights deep inside the network that affect the loss only through later layers. Backpropagation computes all of them efficiently with the **chain rule**:

```text
1. FORWARD pass:  compute every layer's outputs, input → output, and the loss.
2. BACKWARD pass: compute the error signal δ at the output, then propagate it backward:
                  the gradients at layer l are computed from the gradients at layer l+1.
3. UPDATE:        w ← w − λ · ∂J/∂w for every weight.
```

For a unit with output a = f(net), its error signal is δ = ∂J/∂net, and the gradient for a weight w feeding it from input value z is simply **δ × z**.

| Layer | Error signal δ |
|-------|----------------|
| Output (sigmoid + cross-entropy, or softmax + cross-entropy) | `δ_out = y − y*` (prediction minus target) |
| Hidden unit j with sigmoid activation | `δⱼ = (Σₖ δₖ vⱼₖ) · hⱼ(1 − hⱼ)` (weighted sum of the next layer's δ's, times the activation's slope) |

### Worked example: one training step

A 2–2–1 network with sigmoid units everywhere and cross-entropy loss. Training record x = (1, 0), target y* = 1, learning rate λ = 0.5.

```text
Weights:  h₁: w₁₁ = 0.5, w₂₁ = −0.3, b₁ = 0.1
          h₂: w₁₂ = −0.4, w₂₂ = 0.6, b₂ = 0.2
          y : v₁ = 0.7,  v₂ = −0.5,  c = 0.05
```

**Forward pass**

```text
net₁ = 0.1 + 0.5(1) − 0.3(0) = 0.6      h₁ = σ(0.6)  ≈ 0.646
net₂ = 0.2 − 0.4(1) + 0.6(0) = −0.2     h₂ = σ(−0.2) ≈ 0.450
net_y = 0.05 + 0.7(0.646) − 0.5(0.450) ≈ 0.277
y = σ(0.277) ≈ 0.569                    loss = −ln(0.569) ≈ 0.564
```

**Backward pass**

```text
Output:   δ_y = y − y* = 0.569 − 1 = −0.431
          ∂J/∂v₁ = δ_y · h₁ = −0.431 × 0.646 ≈ −0.278
          ∂J/∂v₂ = δ_y · h₂ = −0.431 × 0.450 ≈ −0.194
          ∂J/∂c  = δ_y                     ≈ −0.431

Hidden:   δ₁ = δ_y · v₁ · h₁(1 − h₁) = −0.431 × 0.7  × 0.646 × 0.354 ≈ −0.069
          δ₂ = δ_y · v₂ · h₂(1 − h₂) = −0.431 × −0.5 × 0.450 × 0.550 ≈ +0.053
          ∂J/∂w₁₁ = δ₁ · x₁ ≈ −0.069     ∂J/∂w₁₂ = δ₂ · x₁ ≈ +0.053
          (weights from x₂ get zero gradient, because x₂ = 0)
```

**Update** (w ← w − 0.5 × gradient)

```text
v₁: 0.7 → 0.839     v₂: −0.5 → −0.403     c: 0.05 → 0.266
w₁₁: 0.5 → 0.535    w₁₂: −0.4 → −0.427    b₁: 0.1 → 0.135    b₂: 0.2 → 0.173
```

Running the forward pass again with the new weights gives y ≈ 0.656 and loss ≈ 0.422: the output moved toward the target, and the loss fell. Repeating this for every record, epoch after epoch, is training.

> [!NOTE]
> Libraries such as TensorFlow and PyTorch compute these gradients automatically (automatic differentiation), but they're doing exactly this chain-rule bookkeeping.

---

## What Multilayer Networks Can Represent

- One hidden layer with enough units can approximate any continuous function to any accuracy (the **universal approximation theorem**). "Enough" can be very many, though.
- Deeper networks can often represent the same function with far fewer units, by building features out of features.
- The decision boundary can be any shape: hidden units each contribute a boundary piece, and the output layer combines them.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| MLP | Feed-forward network with one or more hidden layers |
| Parameter count | Σ (units in layer × units in next layer) + one bias per non-input unit |
| Forward pass | Compute outputs layer by layer |
| Backpropagation | Chain rule: δ at layer l from δ at layer l+1 |
| Output δ (sigmoid/softmax + CE) | `y − y*` |
| Hidden δ (sigmoid) | `(Σ δ_next · weight) · h(1 − h)` |
| Weight gradient | `δ × (input to that weight)` |

## Common Mistakes

- Counting the input layer's nodes as neurons or forgetting the biases when counting parameters.
- Using only linear activations and expecting nonlinear boundaries.
- Initializing all weights to the same value (every hidden unit then learns the same thing); use small random values.
- Moving weights **with** the gradient instead of against it.
- Pairing a sigmoid output with squared error for classification; cross-entropy trains faster and better.

---

> **Exercises:** [10 · Neural Networks & Deep Learning exercises](../02-exercises/10-neural-networks-exe.md)
>
> **Quiz:** [Module 10 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=10)
>
> **Project:** [11 · Neural Network from Scratch](../04-projects/11-neural-network-from-scratch/README.md)

---

⬅️ Previous: [10-01: Neurons & Perceptrons](10-01-neurons-and-perceptrons.md)  
➡️ Next: [10-03: Training Neural Networks](10-03-training-neural-networks.md)
