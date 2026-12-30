# 08-03: Holdout & Cross-Validation

Metrics are only meaningful if they're measured on data the model hasn't seen. But labeled data is expensive, and every record you set aside for testing is a record the model can't learn from. This lesson covers the standard ways to split data for evaluation (holdout, repeated holdout, k-fold cross-validation, leave-one-out, stratification) and how to tune a model's settings without fooling yourself.

---

## Training Error vs. Generalization Error

| Error | Measured on | Tells you |
|-------|-------------|-----------|
| **Training error** (resubstitution error) | The records the model was built from | How well it fits what it has seen; optimistic, often near 0 |
| **Generalization error** (test error) | New records from the same population | What you actually care about |

You can't measure generalization error directly (it's defined over all future data), so you **estimate** it on held-out records.

---

## The Holdout Method

Split the labeled data once:

```text
 ┌──────────────────────────────────────┬───────────────────┐
 │        training set (≈ 2/3)          │  test set (≈ 1/3) │
 └──────────────────────────────────────┴───────────────────┘
        build the model here                 measure here
```

Simple and fast, with three weaknesses:

1. **Less data to learn from**: the model is trained on only part of the data.
2. **High variance**: a lucky or unlucky split can make the estimate swing by several percentage points, especially with small datasets.
3. **Unrepresentative splits**: a class may be over- or under-represented in the test set by chance.

### Repeated holdout

Repeat the random split several times and **average** the results. The variance drops, but the test sets overlap, so some records are tested many times and others never.

---

## k-Fold Cross-Validation

Partition the data into **k equal, disjoint folds**. Run k experiments: each fold serves as the test set once, while the other k − 1 folds form the training set. Average the k results.

```text
k = 5        Fold 1   Fold 2   Fold 3   Fold 4   Fold 5
Run 1        TEST     train    train    train    train
Run 2        train    TEST     train    train    train
Run 3        train    train    TEST     train    train
Run 4        train    train    train    TEST     train
Run 5        train    train    train    train    TEST
                                      → estimate = average of the 5 test results
```

Properties:

- Every record is used for **testing exactly once** and for **training k − 1 times**.
- No overlap between test sets, unlike repeated holdout.
- **k = 10** is the usual choice: each model trains on 90% of the data, and experience shows the estimate is reliable.

**Worked example:** 1,000 records, 10-fold CV → each fold has 100 records. Each of the 10 models trains on 900 records and is tested on 100. If the ten test accuracies are 0.81, 0.79, 0.84, 0.80, 0.78, 0.83, 0.82, 0.80, 0.79, 0.84, the estimate is their mean, **0.810**, and the spread (from 0.78 to 0.84) shows how much a single holdout split could have varied.

### Stratification

In **stratified** k-fold CV, each fold keeps (approximately) the same class proportions as the full dataset. With 10% positives overall, every fold has about 10% positives. Without it, a fold might contain almost none of a rare class, and its accuracy would mean little.

> [!TIP]
> The standard recommendation is **stratified 10-fold cross-validation**, and repeating it (say 10 times with different random fold assignments) and averaging gives an even more stable estimate.

### Leave-one-out (LOOCV)

The extreme case **k = n**: each record is its own fold.

| Pros | Cons |
|------|------|
| Uses the maximum data (n − 1 records) for training each time | Trains **n** models: very expensive for large n |
| Deterministic: no random fold assignment | Can't be stratified (each test fold holds one record) |
| | The estimate can have high variance |

---

## What Gets Tested at the End?

Cross-validation estimates how well your **procedure** (algorithm + settings + preprocessing) performs. After you've chosen the procedure, train the final model on **all** the data. The CV estimate is your best guess of how that final model will do.

---

## Tuning Without Cheating: Validation Sets and Nested CV

Most algorithms have **hyperparameters**, settings you choose rather than learn: k in k-NN, the maximum tree depth, the learning rate of a neural network. Choosing them by test-set performance is a quiet form of cheating: you've used the test set to make a modeling decision, so its score is no longer an unbiased estimate.

```text
WRONG: try k = 1, 3, 5, ..., 21 → pick the k with the best TEST accuracy → report that accuracy
       (the test set helped choose k; the reported number is optimistic)
```

Two correct approaches:

**1. Train / validation / test split**

```text
 ┌───────────────────────────┬─────────────┬─────────────┐
 │        training           │ validation  │    test     │
 └───────────────────────────┴─────────────┴─────────────┘
   fit each candidate setting   pick the best   report once, at the very end
```

**2. Nested cross-validation**

An **inner** CV loop (inside each outer training set) chooses the hyperparameters; the **outer** loop measures the whole tuned procedure on folds that played no part in the tuning.

> [!IMPORTANT]
> The same rule covers **every** data-dependent step: imputation values, scaling parameters, bin boundaries, selected features. Fit them inside each training fold, never on the full dataset ([03-03](03-03-normalization-and-transformation.md)).

---

## Imbalanced Data and Resampling

If the training data is heavily imbalanced, a classifier may learn to ignore the rare class. Options:

- **Undersample** the majority class (discard some of its records), or
- **Oversample** the rare class (duplicate or synthesize records).

Apply resampling **inside** the training folds only. If you oversample before splitting, copies of the same record land in both training and test folds, and the model is tested on records it has effectively memorized.

---

## Choosing a Method

| Situation | Method |
|-----------|--------|
| Very large dataset | Single holdout (the variance is already small) |
| Typical dataset | Stratified 10-fold CV (repeated if affordable) |
| Very small dataset | LOOCV, or repeated stratified CV |
| Tuning hyperparameters | Validation set, or nested CV |
| Time-ordered data | Train on the past, test on the future (no shuffling) |

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Holdout | One train/test split (often 2/3 – 1/3) |
| Repeated holdout | Several random splits, averaged; test sets overlap |
| k-fold CV | k disjoint folds; each tests once; average the results |
| Stratified | Every fold keeps the class proportions |
| LOOCV | k = n; expensive, can't stratify |
| Validation set | Held-out training data used to choose hyperparameters |
| Nested CV | Inner loop tunes, outer loop evaluates |

## Common Mistakes

- Tuning hyperparameters on the test set.
- Fitting scalers, imputers, or feature selection on all the data before cross-validating.
- Oversampling before splitting, so duplicates leak into the test folds.
- Forgetting to stratify with imbalanced classes.
- Reporting the mean CV accuracy without the spread across folds.
- Shuffling time series before splitting.

---

> **Exercises:** [08 · Evaluation & Overfitting exercises](../02-exercises/08-evaluation-exe.md)
>
> **Quiz:** [Module 08 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=08)
>
> **Project:** [08 · Evaluation Lab](../04-projects/08-evaluation-lab/README.md)

---

⬅️ Previous: [08-02: ROC Curves, AUC & Costs](08-02-roc-and-cost-sensitive.md)  
➡️ Next: [08-04: Overfitting & Model Selection](08-04-overfitting-and-model-selection.md)
