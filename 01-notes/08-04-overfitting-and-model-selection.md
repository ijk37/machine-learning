# 08-04: Overfitting & Model Selection

A model that memorizes the training data, noise and all, can score perfectly on what it has seen and badly on everything else. That failure, **overfitting**, is the central problem of machine learning, and nearly every technique in this course has a defense against it built in. This lesson explains what overfitting and underfitting look like, why they happen, and how to choose a model of the right complexity.

---

## Underfitting, a Good Fit, Overfitting

```text
     Underfitting                 Good fit                    Overfitting
  (too simple)                 (right complexity)           (too complex)
  y │  ●   ●                   y │  ●   ●                  y │  ●╮  ●
    │ ●  ●   ●  ────            │ ●  ●╱  ●                  │ ●╭╯╰●╮ ●
    │  ●   ●                     │  ●╱  ●                   │╭╯●  ╰╯●
    │────────────               │ ╱●                       │╯   ●
    └──────────── x              └──────────── x            └──────────── x
  Training error: HIGH         Training error: low         Training error: ~0
  Test error:     HIGH         Test error:     LOW         Test error:     HIGH
```

| | Training error | Test error | Cause |
|---|---|---|---|
| **Underfitting** | High | High | Model too simple to capture the pattern |
| **Good fit** | Low | Low (close to training) | Complexity matches the data |
| **Overfitting** | Very low | High | Model has learned noise and accidents of the sample |

**Symptom of overfitting:** a large gap between training accuracy and test (or cross-validated) accuracy. An unpruned tree with 100% training accuracy and 70% test accuracy is a textbook case.

---

## The Complexity Curve

As model complexity grows (more tree nodes, smaller k in k-NN, more hidden units, more training epochs):

```text
error
  │●                                       ← test error: falls, then RISES
  │ ●                                ●  ●
  │  ●                         ●  ●
  │   ●  ●              ●  ●
  │        ●  ●  ●  ●
  │○
  │ ○
  │   ○  ○                                 ← training error: keeps falling
  │         ○  ○  ○  ○  ○  ○  ○  ○  ○  ○
  └──────────────────────────────────────── model complexity (e.g. number of tree nodes)
   underfitting │   sweet spot   │      overfitting
```

The best model sits at the **bottom of the test-error curve**, not at the point of lowest training error.

---

## Why Overfitting Happens

### 1. Not enough training data

With few records, there are many models that fit them all, and most of those models are fitting accidents. More training data narrows the gap between training and test error, because noise patterns don't repeat while real patterns do.

```text
error                                       More data → the gap closes
  │ ●                                        (test error falls toward training error)
  │   ●  ●                ← test error
  │        ●  ●  ●  ●
  │        ○  ○  ○  ○
  │   ○  ○                ← training error rises slightly
  │ ○
  └──────────────────── training set size
```

### 2. High model complexity

A model with enough capacity can memorize anything: a tree with one leaf per record, a 1-NN classifier, a huge neural network.

### 3. The multiple comparison procedure

When an algorithm evaluates many candidate splits or rules and keeps the best, some candidates will look good **by chance**. Consider 50 stock analysts each predicting the market's direction for 10 days by flipping coins. The chance that one particular analyst gets at least 8 of 10 right is about 5.5%, but the chance that **at least one** of the 50 does is about 94%. Picking that analyst and trusting them is overfitting. A tree algorithm that tries thousands of splits at a deep node with few records is in exactly the same position.

### 4. Noise and mislabeled records

Fitting every record perfectly means fitting the mistakes too.

---

## Defenses

| Defense | How it fights overfitting | Where |
|---------|---------------------------|-------|
| **More training data** | Real patterns repeat; noise doesn't | Always worth considering |
| **Pre-pruning** | Stop growing early (max depth, min records, min gain) | Trees, rules |
| **Post-pruning** | Grow fully, then trim using validation error | Trees ([06-04](06-04-trees-in-practice.md)), RIPPER |
| **Simpler model / Occam's razor** | Fewer parameters, less room to memorize | All |
| **Regularization** | Penalize large weights or complexity in the training objective | Regression, neural networks |
| **Larger k** | Average over more neighbors | k-NN |
| **Early stopping, dropout** | Stop training when validation error rises; randomly drop units | Neural networks ([10-04](10-04-deep-learning.md)) |
| **Model selection by cross-validation** | Choose complexity by validated, not training, error | All |

---

## Model Selection: Estimating Generalization Error

To choose among models of different complexity, you need an estimate of each one's generalization error.

### Use a validation set

Hold out part of the **training** data (not the test data) and choose the model with the lowest validation error. Its drawback is less data left for training; cross-validation removes that drawback ([08-03](08-03-holdout-and-cross-validation.md)).

### Incorporate model complexity: Occam's razor

> Given two models with similar generalization error, prefer the simpler one.

A complex model has more chances to fit the data by accident, so its training error is a worse guide to its real performance.

### The pessimistic error estimate

C4.5-style pruning combines training error with a penalty for complexity:

```text
e_gen(T) = [ e(T) + Ω × k ] / N_train

e(T)    = number of training errors of tree T
k       = number of leaves
Ω       = penalty (cost) per leaf, e.g. 0.5
N_train = number of training records
```

**Worked example:** two trees built from **50** training records.

| Tree | Training errors | Leaves | Ω = 0.5 | Ω = 1 |
|------|-----------------|--------|---------|-------|
| T_L (larger) | 6 | 8 | (6 + 4) / 50 = **0.20** | (6 + 8) / 50 = 0.28 |
| T_R (smaller) | 9 | 3 | (9 + 1.5) / 50 = 0.21 | (9 + 3) / 50 = **0.24** |

At Ω = 0.5 the larger tree wins narrowly; at Ω = 1 (a stronger complexity penalty) the smaller tree wins. Ω encodes how much you distrust complexity.

### Minimum description length (MDL)

An information-theoretic version of the same idea: the best model minimizes **cost(model) + cost(errors given the model)**, the total number of bits needed to transmit the model plus the exceptions it gets wrong. A big tree is expensive to describe; a tiny one leaves many expensive exceptions. RIPPER's stopping rule uses this idea ([05-03](05-03-learning-rules.md)).

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Overfitting | Low training error, high test error: learned the noise |
| Underfitting | Both errors high: model too simple |
| Multiple comparisons | Trying many candidates makes some look good by chance |
| Occam's razor | Prefer the simpler of two equally accurate models |
| Pessimistic estimate | `(e(T) + Ω·k) / N_train` |
| MDL | Minimize bits for the model plus bits for its errors |
| Pre- / post-pruning | Stop early / grow fully then trim |

## Common Mistakes

- Judging a model by its training accuracy.
- Assuming the most complex model is the most accurate.
- Treating an unexpectedly strong pattern found after a large search as real without validating it on new data.
- Tuning complexity with the test set.
- Fixing underfitting with tricks for overfitting (pruning a model that's already too simple makes it worse).

---

> **Exercises:** [08 · Evaluation & Overfitting exercises](../02-exercises/08-evaluation-exe.md)
>
> **Quiz:** [Module 08 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=08)
>
> **Project:** [08 · Evaluation Lab](../04-projects/08-evaluation-lab/README.md)

---

⬅️ Previous: [08-03: Holdout & Cross-Validation](08-03-holdout-and-cross-validation.md)  
➡️ Next: [09-01: Simple & Multiple Linear Regression](09-01-linear-regression.md)
