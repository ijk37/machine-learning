# 08 · Exercises: Evaluation & Overfitting

> **Notes reference:** [08-01](../01-notes/08-01-confusion-matrix-and-metrics.md) · [08-02](../01-notes/08-02-roc-and-cost-sensitive.md) · [08-03](../01-notes/08-03-holdout-and-cross-validation.md) · [08-04](../01-notes/08-04-overfitting-and-model-selection.md)
>
> **Quiz:** [Module 08 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=08)

---

## Q1: Metrics from a confusion matrix

A screening model is tested on 1,000 patients (positive = has the condition):

| | Predicted + | Predicted − |
|---|---|---|
| **Actual +** | 60 | 20 |
| **Actual −** | 40 | 880 |

1. Compute accuracy, error rate, precision, recall, specificity, FPR, and F1.
2. What accuracy would a "model" that declares everyone healthy achieve?

**Solution**

```text
1. Accuracy     = (60 + 880) / 1000     = 0.940
   Error rate   = (40 + 20) / 1000      = 0.060
   Precision    = 60 / (60 + 40)        = 0.600
   Recall (TPR) = 60 / (60 + 20)        = 0.750
   Specificity  = 880 / (880 + 40)      ≈ 0.957
   FPR          = 40 / (40 + 880)       ≈ 0.043
   F1           = 2 × 0.6 × 0.75 / (0.6 + 0.75) = 0.9 / 1.35 ≈ 0.667

2. "Everyone healthy": TN = 920, FN = 80   → accuracy = 920 / 1000 = 0.920
```

The model beats the do-nothing baseline by only two points of accuracy, yet it finds 75% of the sick patients while the baseline finds none. With imbalanced classes, accuracy hides almost everything that matters.

---

## Q2: Check the orientation

A software tool prints this matrix, with **predicted** classes in the rows:

| | Actual + | Actual − |
|---|---|---|
| **Predicted +** | 45 | 5 |
| **Predicted −** | 15 | 135 |

1. Compute precision, recall, and specificity correctly.
2. A student assumes the rows are the actual classes. Which numbers come out wrong?

**Solution**

```text
1. TP = 45   FP = 5   FN = 15   TN = 135
   Precision   = 45 / (45 + 5)    = 0.90
   Recall      = 45 / (45 + 15)   = 0.75
   Specificity = 135 / (135 + 5)  ≈ 0.96

2. Misread: TP = 45   FN = 5   FP = 15   TN = 135
   "Precision"   = 45 / 60   = 0.75      (actually the recall)
   "Recall"      = 45 / 50   = 0.90      (actually the precision)
   "Specificity" = 135 / 150 = 0.90      (wrong)
```

Accuracy (0.90) comes out the same either way, so it can't warn you. The misreading **swaps precision and recall**, which could make a model that misses a quarter of the positives look like it catches 90% of them.

---

## Q3: Which metric matters?

For each application, name the metric to watch most closely and explain why.

1. Screening blood samples for a serious but treatable disease.
2. A spam filter that moves suspected spam out of the inbox.
3. Flagging fraudulent transactions when 0.1% are fraud, before choosing a threshold.
4. A search engine's first page of results.

**Solution**

| # | Metric | Why |
|---|--------|-----|
| 1 | **Recall** | A missed case (FN) is far worse than a follow-up test after a false alarm |
| 2 | **Precision** | A real email lost to the spam folder (FP) costs more than one spam message getting through |
| 3 | **AUC** (or precision–recall across thresholds) | Accuracy is useless at 99.9% negatives, and the threshold hasn't been chosen yet |
| 4 | **Precision at the top** (e.g. of the first 10 results) | Users only see the first page; results nobody reaches don't matter |

---

## Q4: Accuracy vs. cost

Two fraud models are tested on 10,000 transactions (100 fraudulent):

| Model | TP | FN | FP | TN |
|-------|----|----|----|----|
| A | 30 | 70 | 10 | 9,890 |
| B | 85 | 15 | 300 | 9,600 |

1. Compute each model's accuracy, precision, recall, and F1.
2. A missed fraud costs $50 and a false alarm costs $1: C(+,−) = 50, C(−,+) = 1. Which model is cheaper?
3. For a probabilistic model, what threshold on P(fraud | x) minimizes expected cost?

**Solution**

```text
1.          Accuracy   Precision          Recall          F1
   Model A   0.992     30/40  = 0.75      30/100 = 0.30   0.43
   Model B   0.969     85/385 ≈ 0.22      85/100 = 0.85   0.35

2. Cost(A) = 70 × 50 + 10 × 1  = 3,500 + 10  = $3,510
   Cost(B) = 15 × 50 + 300 × 1 =   750 + 300 = $1,050     → B is over 3× cheaper

3. Predict fraud when P(+ | x) > C(−,+) / (C(−,+) + C(+,−)) = 1 / 51 ≈ 0.02
```

Model A wins on accuracy, precision, and F1, but Model B is the better business decision, because it misses far fewer of the expensive cases. When the cost matrix is known, **minimize cost**, not error. The very low threshold in part 3 reflects the same idea: flag anything with even a 2% chance of fraud.

---

## Q5: ROC curve and AUC

A classifier scores ten test records:

| Score | 0.95 | 0.90 | 0.80 | 0.75 | 0.60 | 0.55 | 0.45 | 0.40 | 0.30 | 0.10 |
|-------|------|------|------|------|------|------|------|------|------|------|
| Class | + | + | − | + | + | − | − | + | − | − |

1. List the ROC points as the threshold is lowered past each record.
2. Compute the AUC.
3. Give the confusion matrix at threshold 0.5 and locate it on the curve.

**Solution**

```text
1. 5 positives and 5 negatives, so each + adds 0.2 to TPR and each − adds 0.2 to FPR:
   (0, 0) → (0, 0.2) → (0, 0.4) → (0.2, 0.4) → (0.2, 0.6) → (0.2, 0.8)
          → (0.4, 0.8) → (0.6, 0.8) → (0.6, 1.0) → (0.8, 1.0) → (1.0, 1.0)

2. Count the (positive, negative) pairs in which the positive scores higher:
   0.95 → 5    0.90 → 5    0.75 → 4    0.60 → 4    0.40 → 2     total 20 of 25
   AUC = 20 / 25 = 0.80   (the area under the step curve gives the same value)

3. Predict + for scores ≥ 0.5 (the top six):  TP = 4  FP = 2  FN = 1  TN = 3
   TPR = 0.8, FPR = 0.4 → the point (0.4, 0.8)
```

An AUC of 0.80 means a randomly chosen positive outscores a randomly chosen negative 80% of the time. A random ranking scores 0.5, and a perfect one scores 1.0.

---

## Q6: Holdout and cross-validation

A dataset has 600 records, 90 of them positive.

1. A holdout split keeps 2/3 for training. How many records go to each part?
2. In 10-fold cross-validation, how many models are trained, on how many records each? How many times is each record used for testing?
3. With **stratified** folds, how many positives does each test fold contain?
4. How many models does leave-one-out need? How many does 5 × repeated 10-fold need?
5. The ten fold accuracies are 0.82, 0.78, 0.85, 0.80, 0.79, 0.84, 0.81, 0.77, 0.83, 0.81. Report the estimate.
6. Which data trains the final model you deploy?

**Solution**

```text
1. 400 for training, 200 for testing
2. 10 models, each trained on 540 and tested on 60; every record is tested exactly once
3. 90 / 10 = 9 positives (and 51 negatives) per fold, the same 15% as the full data
4. Leave-one-out: 600 models, each trained on 599
   5 × 10-fold: 50 models
5. Mean = 0.810, sample standard deviation ≈ 0.026  → accuracy ≈ 0.81 ± 0.03
6. All 600 records
```

Cross-validation estimates how well the **procedure** works. Once that estimate is in hand, the final model is retrained on everything, since more data can only help it.

---

## Q7: Reading a complexity curve

Trees of increasing size are grown on a training set and checked on a validation set:

| Leaves | 1 | 3 | 5 | 9 | 17 | 33 | 65 |
|--------|---|---|---|---|----|----|----|
| Training error | 0.40 | 0.25 | 0.18 | 0.12 | 0.07 | 0.03 | 0.00 |
| Validation error | 0.41 | 0.27 | 0.21 | 0.19 | 0.22 | 0.26 | 0.31 |

1. Which sizes underfit, and which overfit?
2. Which tree would you choose?
3. Why is the 65-leaf tree's training error worthless as an estimate?
4. Is 0.19 an unbiased estimate of the chosen tree's error on new data?

**Solution**

1. **Underfitting** at 1–5 leaves: both errors are high and falling together. **Overfitting** from 17 leaves on: training error keeps falling while validation error rises.
2. **9 leaves**, where validation error is lowest (0.19).
3. It has memorized the training set, noise included: 0.00 on data it has seen, 0.31 on data it hasn't.
4. **No, it's slightly optimistic.** The validation set was used to pick the winner, so it's no longer independent of the choice. For an honest final number, evaluate the chosen tree on a separate **test** set that played no part in training or selection.

---

## Q8: The multiple comparisons trap

1. An analyst tests 50 trading rules that are actually worthless. Each has a 5% chance of looking significant by pure luck. What is the probability that at least one looks significant? How many are expected to?
2. What if the analyst uses a stricter 1% threshold?
3. How does this explain overfitting deep in a decision tree?

**Solution**

```text
1. P(at least one) = 1 − 0.95⁵⁰ ≈ 0.92        expected number = 50 × 0.05 = 2.5
2. P(at least one) = 1 − 0.99⁵⁰ ≈ 0.39        still better than 1 in 3
```

3. Every split picks the **best of many** candidate tests. Deep in the tree, nodes hold few records, so among dozens of candidates one will separate them well **by chance**, and the tree adopts it as if it were real. The defenses are the same as for the analyst: require more evidence (a minimum number of records per node), test on fresh data (a validation set), or penalize the number of choices made (pruning).

---

⬅️ Previous: [07 · Exercises: Bayes & Nearest Neighbors](07-bayes-knn-exe.md)  
➡️ Next: [09 · Exercises: Regression & Linear Models](09-regression-linear-models-exe.md)
