# 10 · Exercises: Neural Networks & Deep Learning

> **Notes reference:** [10-01](../01-notes/10-01-neurons-and-perceptrons.md) · [10-02](../01-notes/10-02-multilayer-networks-and-backprop.md) · [10-03](../01-notes/10-03-training-neural-networks.md) · [10-04](../01-notes/10-04-deep-learning.md)
>
> **Quiz:** [Module 10 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=10)

---

## Q1: Logic gates with one perceptron

Inputs are 0 or 1. The perceptron computes Z = w₀ + w₁x₁ + w₂x₂ and outputs +1 ("true") when Z ≥ 0, −1 otherwise.

1. Find weights for **NAND**, **NOR**, and **x₁ AND NOT x₂**, and verify them.
2. Prove that no weights compute **XOR**.

**Solution**

1. One valid choice for each (many others work):

    ```text
    NAND:            w = (1.5, −1, −1)    Z = 1.5, 0.5, 0.5, −0.5    → +1, +1, +1, −1
    NOR:             w = (0.5, −1, −1)    Z = 0.5, −0.5, −0.5, −1.5  → +1, −1, −1, −1
    x₁ AND NOT x₂:   w = (−0.5, 1, −1)    Z = −0.5, −1.5, 0.5, −0.5  → −1, −1, +1, −1
                                          (inputs in the order (0,0), (0,1), (1,0), (1,1))
    ```

2. XOR needs all four of these conditions:

    ```text
    (0,0) → false:   w₀ < 0
    (0,1) → true:    w₀ + w₂ ≥ 0
    (1,0) → true:    w₀ + w₁ ≥ 0
    (1,1) → false:   w₀ + w₁ + w₂ < 0
    ```

    Adding the middle two gives 2w₀ + w₁ + w₂ ≥ 0, so w₀ + w₁ + w₂ ≥ −w₀, which is **positive** because w₀ < 0. That contradicts the last condition, so no single line separates XOR's true points from its false ones.

---

## Q2: XOR with a hidden layer

Using step(z) = 1 if z ≥ 0, else 0, verify that this network computes XOR, and describe what each unit does:

```text
h₁ = step(x₁ + x₂ − 0.5)
h₂ = step(1.5 − x₁ − x₂)
y  = step(h₁ + h₂ − 1.5)
```

**Solution**

| x₁ | x₂ | h₁ | h₂ | h₁ + h₂ − 1.5 | y |
|----|----|----|----|---------------|---|
| 0 | 0 | 0 | 1 | −0.5 | 0 |
| 0 | 1 | 1 | 1 | 0.5 | **1** |
| 1 | 0 | 1 | 1 | 0.5 | **1** |
| 1 | 1 | 1 | 0 | −0.5 | 0 |

h₁ is **OR** and h₂ is **NAND**, and y is the **AND** of the two: "at least one, but not both". Geometrically, each hidden unit draws one line, and the output unit keeps the band between the two lines. The hidden layer turns a problem that isn't linearly separable into one that is.

---

## Q3: The perceptron learning rule

Train a perceptron on **AND** with targets ±1, using wⱼ ← wⱼ + λ(y − ŷ)xⱼ with λ = 0.5 and x₀ = 1. Start at w = (0, 0, 0) and predict +1 when Z ≥ 0. Present the inputs in the order (0,0), (0,1), (1,0), (1,1).

1. Run one epoch, showing every update.
2. Does the weight vector at the end of the epoch classify all four inputs correctly?

**Solution**

```text
1. (0,0) y=−1:  Z = 0   → ŷ = +1 ✗   w ← (0,0,0) + 0.5(−2)(1,0,0)  = (−1, 0, 0)
   (0,1) y=−1:  Z = −1  → ŷ = −1 ✓
   (1,0) y=−1:  Z = −1  → ŷ = −1 ✓
   (1,1) y=+1:  Z = −1  → ŷ = −1 ✗   w ← (−1,0,0) + 0.5(2)(1,1,1)  = (0, 1, 1)

2. With w = (0, 1, 1):  Z = 0, 1, 1, 2 → every input is predicted +1
   Only (1,1) is right, so training must continue.
```

The update fixed the last mistake but undid earlier progress, which is typical for the perceptron. Because AND is linearly separable, it's guaranteed to converge. Here it reaches w = (−3, 2, 1) during epoch 5 and makes no mistakes in epoch 6.

---

## Q4: Counting parameters

Count the weights plus biases in each fully connected network:

1. 8 inputs → 16 hidden → 8 hidden → 3 outputs.
2. 784 inputs (a 28 × 28 image) → 128 hidden → 10 outputs.

**Solution**

```text
1. (8×16 + 16) + (16×8 + 8) + (8×3 + 3) = 144 + 136 + 27 = 307
2. (784×128 + 128) + (128×10 + 10) = 100,480 + 1,290 = 101,770
```

In the second network, the first layer holds 98.7% of the parameters. Connecting every pixel to every hidden unit is expensive, and it ignores the fact that nearby pixels belong together. Convolutional networks fix both problems by sharing small filters across the image.

---

## Q5: A forward pass

A 2–2–1 network has sigmoid units everywhere. Training record x = (0.5, 1.0), target y* = 0.

```text
h₁:  w₁₁ = 0.4,  w₂₁ = −0.2,  b₁ = 0.1
h₂:  w₁₂ = 0.3,  w₂₂ = 0.5,   b₂ = −0.4
y :  v₁ = 0.6,   v₂ = −0.8,   c = 0.2
```

Compute h₁, h₂, the output y, and the cross-entropy loss.

**Solution**

```text
net₁  = 0.1 + 0.4(0.5) − 0.2(1.0)   = 0.10     h₁ = σ(0.10) ≈ 0.525
net₂  = −0.4 + 0.3(0.5) + 0.5(1.0)  = 0.25     h₂ = σ(0.25) ≈ 0.562
net_y = 0.2 + 0.6(0.525) − 0.8(0.562) ≈ 0.065
y     = σ(0.065) ≈ 0.516
loss  = −ln(1 − y) = −ln(0.484) ≈ 0.726        (the target is 0)
```

The network gives a 52% probability to the class it should rate at 0%, so the loss is high.

---

## Q6: One step of backpropagation

Continue Q5 with learning rate λ = 0.5.

1. Compute δ for the output and for both hidden units.
2. Compute the gradients for v₁, v₂, c, and the four input weights.
3. Update the weights and check that the loss falls.

**Solution**

```text
1. Output:  δ_y = y − y* = 0.516 − 0 = 0.516
   Hidden:  δ₁ = δ_y · v₁ · h₁(1 − h₁) = 0.516 × 0.6  × 0.525 × 0.475 ≈ +0.077
            δ₂ = δ_y · v₂ · h₂(1 − h₂) = 0.516 × −0.8 × 0.562 × 0.438 ≈ −0.102

2. ∂J/∂v₁ = δ_y · h₁ ≈ 0.271     ∂J/∂v₂ = δ_y · h₂ ≈ 0.290     ∂J/∂c = δ_y ≈ 0.516
   ∂J/∂w₁₁ = δ₁ · x₁ ≈ 0.039     ∂J/∂w₂₁ = δ₁ · x₂ ≈ 0.077
   ∂J/∂w₁₂ = δ₂ · x₁ ≈ −0.051    ∂J/∂w₂₂ = δ₂ · x₂ ≈ −0.102

3. w ← w − 0.5 × gradient:
   v₁: 0.6 → 0.465     v₂: −0.8 → −0.945     c: 0.2 → −0.058
   w₁₁: 0.4 → 0.381    w₂₁: −0.2 → −0.239    b₁: 0.1 → 0.061
   w₁₂: 0.3 → 0.325    w₂₂: 0.5 → 0.551      b₂: −0.4 → −0.349

   New forward pass: y ≈ 0.406, loss ≈ 0.520   (down from 0.726)
```

Every change pushes the output toward 0: the weight on the positive hidden path (v₁) shrinks and the negative one (v₂) grows more negative. The hidden units shift so that h₂, which reaches the output through a negative weight, becomes more active.

---

## Q7: Activation functions

1. Compute σ(z), tanh(z), and ReLU(z), with their derivatives, at z = −2, 0, and 2.
2. Through how much can a gradient shrink after passing back through 6 sigmoid layers? Why does ReLU help?

**Solution**

```text
1.  z    σ(z)    σ′ = σ(1 − σ)    tanh(z)   tanh′ = 1 − tanh²    ReLU   ReLU′
   −2    0.119      0.105         −0.964        0.071             0      0
    0    0.500      0.250          0.000        1.000             0      — (0 or 1 by convention)
    2    0.881      0.105          0.964        0.071             2      1
```

2. σ′ is at most 0.25, so each sigmoid layer multiplies the backpropagated gradient by **at most 0.25**. After 6 layers that's 0.25⁶ ≈ 0.00024: the early layers barely learn (the **vanishing gradient** problem). ReLU's derivative is exactly 1 for every active unit, so gradients pass through unchanged. The catch is that a unit stuck at z < 0 gets no gradient at all.

---

## Q8: Training in practice

1. A training set has 60,000 records and the mini-batch size is 100. How many weight updates happen per epoch, and in 20 epochs?
2. Validation loss after each epoch:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|-------|---|---|---|---|---|---|---|---|---|----|
| Val. loss | 0.62 | 0.48 | 0.41 | 0.37 | 0.35 | 0.34 | 0.35 | 0.36 | 0.38 | 0.41 |

   With early stopping and a patience of 3 epochs, when does training stop, and which weights are kept?

3. A network was trained with dropout (p = 0.5). What changes at prediction time?

**Solution**

1. 60,000 / 100 = **600 updates per epoch**, so 12,000 in 20 epochs. (Full-batch gradient descent would make just 20.)
2. The best validation loss is 0.34 at **epoch 6**. Epochs 7, 8, and 9 fail to improve on it, so training **stops after epoch 9** and restores the weights from epoch 6. The rise after epoch 6 is overfitting setting in.
3. Dropout is **switched off**: every unit is used, with outputs scaled so that each unit's expected total input matches training. Leaving dropout on would make predictions random and systematically weaker.

---

## Q9: Designing the input and output layers

A network predicts outcomes for loan applicants from **age** (years), **income** (dollars), **region** (North, South, East, West), and **owns home** (yes/no).

1. How many input nodes are needed, and how should each attribute be encoded?
2. Choose the output layer and loss for each target: (a) default yes/no; (b) credit grade Good/Fair/Poor; (c) the loan amount in dollars.
3. For target (b) the output scores are (1.5, 0.5, −0.5). Compute the softmax probabilities, and the loss if the true grade is Good, and then if it's Poor.

**Solution**

1. **7 input nodes**: age 1 (standardized), income 1 (standardized), region 4 (one-hot), owns home 1 (0/1). Without scaling, income in dollars would swamp the other inputs.
2. One output layer per target:

| Target | Output nodes | Activation | Loss |
|--------|--------------|------------|------|
| (a) Default yes/no | 1 | Sigmoid | Binary cross-entropy |
| (b) Credit grade | 3 | Softmax | Categorical cross-entropy |
| (c) Loan amount | 1 | Linear | Squared error |

3. Exponentiate, then normalize:

```text
e^1.5 ≈ 4.482    e^0.5 ≈ 1.649    e^−0.5 ≈ 0.607    sum ≈ 6.737
softmax = (4.482, 1.649, 0.607) / 6.737 ≈ (0.665, 0.245, 0.090)

True grade Good:  loss = −ln 0.665 ≈ 0.41
True grade Poor:  loss = −ln 0.090 ≈ 2.41
```

The probabilities always sum to 1. Each loss depends only on the probability given to the true class, so the confident wrong answer costs far more.

---

⬅️ Previous: [09 · Exercises: Regression & Linear Models](09-regression-linear-models-exe.md)  
➡️ Next: [All exercise sets](README.md)
