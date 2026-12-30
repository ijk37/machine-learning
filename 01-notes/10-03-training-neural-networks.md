# 10-03: Training Neural Networks

Backpropagation tells you how to compute gradients. Getting a network to actually learn well depends on a dozen practical decisions: how to encode the inputs, how many layers and units to use, how to initialize the weights, which learning rate, how many epochs, how big a batch. This lesson collects those design choices and the diagnostic habits that keep training on track.

---

## Preparing the Inputs

Neural networks need **numeric, scaled** inputs.

| Attribute type | Encoding | Number of input nodes |
|----------------|----------|-----------------------|
| Continuous | Standardize (z-score) or min-max to [0, 1] | 1 |
| Binary | 0/1 | 1 |
| Nominal with k values | One-hot (k nodes), or a compact binary code (about log₂ k nodes) | k (or ⌈log₂ k⌉) |
| Ordinal | Rank, scaled to [0, 1] | 1 |
| Missing values | Impute, and optionally add a 0/1 "was missing" input | +1 per flagged attribute |

Unscaled inputs make some weights need huge updates and others tiny ones, so no single learning rate works well. Scale with statistics from the training data only ([03-03](03-03-normalization-and-transformation.md)).

---

## Designing the Output Layer

| Task | Output nodes | Activation | Loss |
|------|--------------|------------|------|
| Two classes | **1** (probability of the positive class) | Sigmoid | Binary cross-entropy |
| k classes | **k** (one per class), or about log₂ k with a binary code | Softmax | Categorical cross-entropy |
| Regression | 1 per target | Linear | Squared error |

---

## Choosing the Architecture

| Choice | Guidance |
|--------|----------|
| **Number of hidden layers** | Start with 1–2 for tabular data; deep architectures pay off for images, audio, and text |
| **Units per hidden layer** | Enough to fit the training data well; too many invites overfitting. Common starting points lie between the input and output sizes, or powers of 2 (16, 32, 64) |
| **Hidden activation** | ReLU by default; tanh is a reasonable alternative for small networks |

There's no formula. Treat these as **hyperparameters** and choose them with a validation set or cross-validation ([08-03](08-03-holdout-and-cross-validation.md)).

---

## Initializing the Weights

- Use **small random values** (e.g., drawn from a narrow normal or uniform distribution). If every weight starts equal, every hidden unit computes the same thing and receives the same update: the symmetry never breaks.
- Biases can start at 0.
- Scaled schemes (Xavier/Glorot for tanh, He for ReLU) set the spread by the number of inputs to each unit, keeping signals from shrinking or exploding as they pass through layers.
- Because initialization is random, two training runs give different networks. Fix the random seed to make results reproducible, and average over several runs when comparing designs.

---

## The Training Loop

```text
initialize weights randomly
for epoch = 1, 2, ..., max_epochs:
    shuffle the training records
    for each mini-batch:
        forward pass  → predictions and loss
        backward pass → gradients
        update every weight: w ← w − λ ∂J/∂w
    compute training loss and validation loss; keep a history
    stop early if validation loss hasn't improved for a while
```

| Hyperparameter | Typical starting values | Effect |
|----------------|-------------------------|--------|
| **Learning rate λ** | 0.1 to 0.0001 | Too large: loss jumps or diverges. Too small: painfully slow |
| **Epochs** | Until validation loss stops improving | Too many: overfitting |
| **Mini-batch size** | 16–256 | Smaller: noisier, often generalizes better. Larger: smoother, faster on GPUs |

Weights are updated after every mini-batch; an **epoch** is one full pass through the training data, and training continues until the loss stops changing meaningfully.

---

## Reading the Loss Curves

Plot training and validation loss against the epoch. The shape tells you what to do next:

```text
 Healthy                     Overfitting                  Learning rate too high
 loss                        loss                         loss
  │●                          │●                           │●   ●
  │ ●○                        │ ●○          ○ ○ ○ val      │  ●   ●  ●
  │  ●○○                      │  ●○○   ○ ○                 │ ●  ●   ●  ●  ●
  │   ● ○○○○○ val             │   ●  ○                     │    (erratic, may grow)
  │    ●●●●●● train           │    ●●●●●●●●● train         │
  └────────── epoch           └──────────── epoch          └──────────── epoch
                                  ↑ stop here
```

| Symptom | Likely cause | Try |
|---------|--------------|-----|
| Both losses high and flat | Underfitting, or learning rate too small | Bigger network, higher λ, more epochs, better features |
| Training loss falls, validation loss rises | Overfitting | Early stopping, dropout, regularization, more data, smaller network |
| Loss jumps around or grows | Learning rate too large | Lower λ |
| Loss becomes `NaN` | Numerical blow-up | Lower λ; check input scaling |
| Training loss stalls early | Saturated units, poor initialization | ReLU, better initialization, scaled inputs |

---

## Regularization

Techniques that discourage memorization:

| Technique | How |
|-----------|-----|
| **Early stopping** | Keep the weights from the epoch with the best validation loss |
| **Weight decay (L2)** | Add `α Σ w²` to the loss; large weights are penalized |
| **Dropout** | Randomly switch off units during training ([10-04](10-04-deep-learning.md)) |
| **More data / augmentation** | Real patterns repeat; noise doesn't |
| **Smaller network** | Fewer parameters, less capacity to memorize |

---

## Strengths and Weaknesses of ANNs

| Strengths | Weaknesses |
|-----------|------------|
| Model complex nonlinear relationships | Need lots of data to avoid overfitting |
| Handle redundant attributes (weights adapt) | Many hyperparameters to tune |
| Robust to some noise | Training is slow; results vary with random initialization |
| Scale to huge datasets with mini-batch SGD and GPUs | Hard to interpret ("black box") |
| Learn features from raw data (with enough depth) | Sensitive to input scaling; missing values need handling |

For small tabular datasets, a well-tuned tree, logistic regression, or Naive Bayes often matches or beats a neural network and is far easier to explain. [Project 12](../04-projects/12-capstone-classification-study/README.md) puts that to the test.

---

## Quick Reference

| Decision | Default to start with |
|----------|-----------------------|
| Continuous inputs | Standardize |
| Nominal inputs | One-hot |
| Hidden activation | ReLU (tanh for small nets) |
| Binary output | 1 sigmoid unit + binary cross-entropy |
| k-class output | k softmax units + cross-entropy |
| Initialization | Small random values (Xavier/He) |
| Stopping | Early stopping on validation loss |

## Common Mistakes

- Feeding unscaled or integer-coded nominal inputs.
- Using k output nodes with sigmoid instead of softmax for mutually exclusive classes (or the reverse).
- Judging training by the training loss alone, without a validation curve.
- Comparing two architectures from a single run each; random initialization alone can change the result.
- Reaching for a neural network on a small tabular dataset without trying simpler models first.

---

> **Exercises:** [10 · Neural Networks & Deep Learning exercises](../02-exercises/10-neural-networks-exe.md)
>
> **Quiz:** [Module 10 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=10)
>
> **Project:** [11 · Neural Network from Scratch](../04-projects/11-neural-network-from-scratch/README.md)

---

⬅️ Previous: [10-02: Multilayer Networks & Backpropagation](10-02-multilayer-networks-and-backprop.md)  
➡️ Next: [10-04: Deep Learning](10-04-deep-learning.md)
