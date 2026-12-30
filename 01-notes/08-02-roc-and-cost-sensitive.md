# 08-02: ROC Curves, AUC & Costs

A confusion matrix describes a classifier at **one** decision threshold. But most classifiers output a score (Naive Bayes probabilities, logistic regression outputs, neural network activations, the fraction of k-NN neighbors voting yes), and the threshold is your choice. This lesson shows how to evaluate a classifier across **all** thresholds with an **ROC curve** and its area (**AUC**), and how to pick a threshold or a model when errors have different **costs**.

---

## Scores and Thresholds

```text
record:   r1    r2    r3    r4    r5    r6    r7    r8    r9    r10
score:   0.95  0.85  0.78  0.70  0.62  0.55  0.48  0.40  0.30  0.20
actual:    +     +     −     +     −     +     −     −     +     −

threshold 0.5  → predict + for r1–r6:   TP = 4, FP = 2, FN = 1, TN = 3
threshold 0.8  → predict + for r1–r2:   TP = 2, FP = 0, FN = 3, TN = 5
```

Each threshold gives a different confusion matrix. Rather than pick one blindly, plot them all.

---

## The ROC Curve

An **ROC curve** (receiver operating characteristic) plots, for every threshold:

- **y-axis:** true positive rate, `TPR = TP / (TP + FN)` (recall)
- **x-axis:** false positive rate, `FPR = FP / (FP + TN)`

### Building one by hand

Sort by score (descending), lower the threshold one record at a time, and record (FPR, TPR). Here there are 5 positives and 5 negatives:

| Threshold (score ≥) | TP | FP | TPR | FPR |
|---------------------|----|----|-----|-----|
| (above all) | 0 | 0 | 0.0 | 0.0 |
| 0.95 | 1 | 0 | 0.2 | 0.0 |
| 0.85 | 2 | 0 | 0.4 | 0.0 |
| 0.78 | 2 | 1 | 0.4 | 0.2 |
| 0.70 | 3 | 1 | 0.6 | 0.2 |
| 0.62 | 3 | 2 | 0.6 | 0.4 |
| 0.55 | 4 | 2 | 0.8 | 0.4 |
| 0.48 | 4 | 3 | 0.8 | 0.6 |
| 0.40 | 4 | 4 | 0.8 | 0.8 |
| 0.30 | 5 | 4 | 1.0 | 0.8 |
| 0.20 | 5 | 5 | 1.0 | 1.0 |

Each positive moves the curve **up** by 1/5; each negative moves it **right** by 1/5.

```text
 TPR
 1.0 ┤                       ┌─────●
     │                       │  ·
 0.8 ┤           ┌───────────┘
     │           │        ·
 0.6 ┤     ┌─────┘     ·
     │     │        ·
 0.4 ●─────┘     ·              ━ the staircase = this classifier's ROC curve
     ┃        ·                 · the diagonal  = random guessing
 0.2 ┃     ·
     ┃  ·
 0.0 ●──────────────────────────────
     0.0   0.2   0.4   0.6   0.8   1.0   FPR
```

### Reading an ROC curve

| Point / shape | Meaning |
|---------------|---------|
| (0, 0) | Threshold so high nothing is predicted positive |
| (1, 1) | Threshold so low everything is predicted positive |
| (0, 1), top-left corner | Perfect classifier: all positives caught, no false alarms |
| The diagonal TPR = FPR | Random guessing |
| Below the diagonal | Worse than random (flip the predictions and it becomes better than random) |
| A curve that bows toward the top-left | A good classifier |

---

## AUC: The Area Under the Curve

The **AUC** summarizes the whole curve in one number between 0 and 1:

| AUC | Interpretation |
|-----|----------------|
| 1.0 | Perfect ranking |
| 0.9–1.0 | Excellent |
| 0.7–0.9 | Useful |
| 0.5 | No better than random |
| < 0.5 | Systematically wrong |

For the example above, the area (summing the rectangles under the staircase) is **0.72**.

AUC has a neat interpretation: it's the **probability that a randomly chosen positive gets a higher score than a randomly chosen negative**. Check it: there are 5 × 5 = 25 (positive, negative) pairs, and in 18 of them the positive scores higher, so AUC = 18/25 = 0.72.

Because it doesn't depend on any single threshold or on the class proportions, AUC is a good way to **compare models**, especially with imbalanced classes.

---

## Cost-Sensitive Evaluation

Accuracy treats every error the same. In reality, errors have different costs. Write them in a **cost matrix**:

| | Predicted + | Predicted − |
|---|---|---|
| **Actual +** | C(+,+) = 0 | C(+,−) = **10** (miss a fraud) |
| **Actual −** | C(−,+) = **1** (false alarm: a call to the customer) | C(−,−) = 0 |

The total cost of a model is the sum of each cell's count times its cost.

### Worked example: the more accurate model loses

Two models tested on the same 200 records (60 positive):

| | TP | FN | FP | TN | Accuracy | Cost = 10·FN + 1·FP |
|---|---|---|---|---|---|---|
| **Model 1** | 45 | 15 | 30 | 110 | **77.5%** | 150 + 30 = **180** |
| **Model 2** | 55 | 5 | 60 | 80 | 67.5% | 50 + 60 = **110** |

Model 1 is more accurate; Model 2 is **cheaper**, because it misses far fewer positives. If the cost matrix reflects reality, Model 2 is the better choice.

### Choosing a threshold from costs

For a probabilistic classifier, predict positive when the expected cost of doing so is lower:

```text
predict +  if  P(+ | x) · C(+,−)  >  P(− | x) · C(−,+)
           ⇔  P(+ | x)  >  C(−,+) / (C(−,+) + C(+,−))

With C(−,+) = 1 and C(+,−) = 10:   threshold = 1 / 11 ≈ 0.09
```

When misses are ten times as expensive as false alarms, flag anything with more than about a 9% chance of being positive, not the default 50%.

---

## Dealing with Imbalance During Training

Evaluation metrics expose imbalance; these techniques address it during training:

| Technique | How |
|-----------|-----|
| **Undersampling** | Use fewer majority-class records for training |
| **Oversampling** | Repeat (or synthesize) minority-class records |
| **Class weights / costs** | Make errors on the minority class count more in training |
| **Threshold moving** | Train normally, then lower the decision threshold for the minority class |

Resample the **training** data only. The test data must keep the real-world class proportions, or your evaluation won't reflect deployment.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| ROC curve | TPR vs. FPR across all thresholds |
| Top-left corner | Perfect classifier |
| Diagonal | Random guessing |
| AUC | Area under ROC = P(random positive scores above random negative) |
| Cost matrix | Cost of each (actual, predicted) combination |
| Cost-based threshold | `C(−,+) / (C(−,+) + C(+,−))` |

## Common Mistakes

- Putting precision (instead of FPR) on the ROC x-axis; that's a precision–recall curve, a different plot.
- Comparing models by accuracy when the costs of errors are very different.
- Always using a threshold of 0.5 regardless of costs or class balance.
- Resampling the test set to balance it.
- Reading AUC = 0.5 as "half right"; it means no ranking ability at all.

---

> **Exercises:** [08 · Evaluation & Overfitting exercises](../02-exercises/08-evaluation-exe.md)
>
> **Quiz:** [Module 08 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=08)
>
> **Project:** [08 · Evaluation Lab](../04-projects/08-evaluation-lab/README.md)

---

⬅️ Previous: [08-01: Confusion Matrix & Metrics](08-01-confusion-matrix-and-metrics.md)  
➡️ Next: [08-03: Holdout & Cross-Validation](08-03-holdout-and-cross-validation.md)
