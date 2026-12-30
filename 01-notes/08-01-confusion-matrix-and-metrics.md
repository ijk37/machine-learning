# 08-01: Confusion Matrix & Metrics

"The model is 98% accurate" sounds impressive until you learn that 98% of the records belong to one class and the model never predicts the other. A single number hides **which** mistakes a classifier makes, and different mistakes have very different costs: missing a cancer is not the same as a false alarm. This lesson builds the **confusion matrix** and the family of metrics derived from it: accuracy, precision, recall, specificity, false positive rate, and the F-measure.

---

## The Confusion Matrix

For a binary problem, call one class **positive** (usually the rare or important one: fraud, disease, spam) and the other **negative**. Every prediction lands in one of four cells:

| | **Predicted +** | **Predicted −** |
|---|---|---|
| **Actual +** | **TP** (true positive): correctly flagged | **FN** (false negative): missed |
| **Actual −** | **FP** (false positive): false alarm | **TN** (true negative): correctly cleared |

```text
"True/False"   = was the prediction right?
"Positive/Negative" = what did the model predict?

FP: predicted +, actually −   (Type I error,  "false alarm")
FN: predicted −, actually +   (Type II error, "miss")
```

> [!WARNING]
> Some books and tools put **predicted** classes in the rows and **actual** classes in the columns. Always check the orientation before reading a confusion matrix.

---

## The Metrics

| Metric | Formula | Question it answers |
|--------|---------|---------------------|
| **Accuracy** | `(TP + TN) / N` | What fraction of all predictions were right? |
| **Error rate** | `(FP + FN) / N = 1 − accuracy` | What fraction were wrong? |
| **Precision** | `TP / (TP + FP)` | Of the records **predicted** positive, how many really are? |
| **Recall = Sensitivity = TPR** | `TP / (TP + FN)` | Of the **actual** positives, how many did we catch? |
| **Specificity = TNR** | `TN / (TN + FP)` | Of the actual negatives, how many did we correctly clear? |
| **False positive rate (FPR)** | `FP / (FP + TN) = 1 − specificity` | Of the actual negatives, how many raised a false alarm? |
| **F1-measure** | `2 · P · R / (P + R)` | One number balancing precision and recall |

The F1-measure is the **harmonic mean** of precision and recall. Written in terms of the matrix cells, `F1 = 2TP / (2TP + FP + FN)`. The harmonic mean is pulled toward the smaller of the two values, so a model can't score well by excelling at one and neglecting the other.

---

## Worked Example

A screening model is tested on **200** patients, **60** of whom have the condition.

| | Predicted + | Predicted − | Total |
|---|---|---|---|
| **Actual +** | TP = 45 | FN = 15 | 60 |
| **Actual −** | FP = 30 | TN = 110 | 140 |
| **Total** | 75 | 125 | 200 |

```text
Accuracy    = (45 + 110) / 200       = 155/200 = 0.775
Precision   = 45 / (45 + 30)         = 45/75   = 0.600
Recall/TPR  = 45 / (45 + 15)         = 45/60   = 0.750
Specificity = 110 / (110 + 30)       = 110/140 ≈ 0.786
FPR         = 30 / 140               ≈ 0.214   (= 1 − 0.786)
F1          = 2(0.6)(0.75)/(0.6 + 0.75) = 0.9/1.35 ≈ 0.667
```

Reading it: the model catches 75% of sick patients (recall), but only 60% of the patients it flags are actually sick (precision).

> [!TIP]
> The denominators are where people slip. **Precision** divides by the **predicted** positives (the column). **Recall** divides by the **actual** positives (the row).

---

## Why Accuracy Misleads: The Imbalance Trap

A fraud dataset has **1,000** transactions, **20** of them fraudulent. A "classifier" that always predicts *legitimate*:

| | Predicted fraud | Predicted legit |
|---|---|---|
| **Actual fraud** | TP = 0 | FN = 20 |
| **Actual legit** | FP = 0 | TN = 980 |

```text
Accuracy = 980 / 1,000 = 98%      ← looks excellent
Recall   = 0 / 20      = 0%       ← catches no fraud at all
Precision = 0 / 0      undefined  (it never predicts fraud)
```

When classes are imbalanced, accuracy mostly measures how well the model handles the **majority** class. Report recall, precision, and F1 for the minority class, and always compare against the majority-class baseline.

---

## Which Metric When?

| Situation | Priority | Why |
|-----------|----------|-----|
| Disease screening, fraud detection, safety faults | **Recall** | A miss (FN) is very costly; false alarms can be checked further |
| Spam filtering, recommendations, legal evidence | **Precision** | A false alarm (FP) is very costly: a lost important email, a bad recommendation |
| Clearing negatives correctly (confirmatory tests) | **Specificity** | Few healthy people should be told they're sick |
| Imbalanced data, both errors matter | **F1** | Balances precision and recall |
| Balanced classes, equal error costs | **Accuracy** | Then it's a fair summary |

### The precision–recall trade-off

Most classifiers produce a **score** (a probability) and compare it to a threshold. Moving the threshold trades one metric for the other:

```text
threshold high (flag only very confident cases) → fewer FP, more FN → precision ↑, recall ↓
threshold low  (flag anything suspicious)       → more FP, fewer FN → precision ↓, recall ↑
```

[08-02](08-02-roc-and-cost-sensitive.md) shows how to see every threshold at once with an ROC curve.

---

## More Than Two Classes

The confusion matrix becomes c × c, with correct predictions on the diagonal. Accuracy is still the diagonal sum over N. Precision and recall are computed **per class** (treating that class as positive and all others as negative), then averaged:

- **Macro-average:** average the per-class values equally (every class counts the same).
- **Micro-average:** pool all the TP, FP, and FN counts first (every record counts the same).

---

## Quick Reference

| Metric | Formula | Also called |
|--------|---------|-------------|
| Accuracy | `(TP+TN)/N` | |
| Precision | `TP/(TP+FP)` | Positive predictive value |
| Recall | `TP/(TP+FN)` | Sensitivity, TPR, hit rate |
| Specificity | `TN/(TN+FP)` | TNR |
| FPR | `FP/(FP+TN)` | 1 − specificity, false alarm rate |
| F1 | `2PR/(P+R)` = `2TP/(2TP+FP+FN)` | F-measure, F-score |

## Common Mistakes

- Reporting accuracy alone on imbalanced data.
- Swapping precision and recall (check: which denominator, predicted or actual?).
- Reading a confusion matrix with the wrong orientation.
- Forgetting that recall, sensitivity, and TPR are three names for one number.
- Calculating F1 as the arithmetic mean of precision and recall.

---

> **Exercises:** [08 · Evaluation & Overfitting exercises](../02-exercises/08-evaluation-exe.md)
>
> **Quiz:** [Module 08 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=08)
>
> **Project:** [08 · Evaluation Lab](../04-projects/08-evaluation-lab/README.md)

---

⬅️ Previous: [07-03: k-Nearest Neighbors](07-03-k-nearest-neighbors.md)  
➡️ Next: [08-02: ROC Curves, AUC & Costs](08-02-roc-and-cost-sensitive.md)
