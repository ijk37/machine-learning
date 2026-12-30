# 07-01: Bayes' Theorem for Classification

Trees and rules give hard answers: this record is class Yes. Many decisions need more than that: *how sure* is the model? A fraud system might block a transaction at 95% confidence but only flag it for review at 60%. **Bayesian classifiers** answer with a probability for every class, computed from simple counts. This lesson covers the probability you need, Bayes' theorem, and how it becomes a classifier; [07-02](07-02-naive-bayes.md) makes it practical.

---

## Probability Refresher

| Notation | Meaning | Example |
|----------|---------|---------|
| `P(A)` | Probability that A happens | P(email is spam) = 0.3 |
| `P(A, B)` | Probability that A **and** B both happen (joint) | P(spam and contains "free") |
| `P(A | B)` | Probability of A **given** that B is known to have happened (conditional) | P(spam given it contains "free") |

The link between joint and conditional probability:

```text
P(A, B) = P(A | B) · P(B) = P(B | A) · P(A)
```

**Independence:** A and B are independent if knowing one tells you nothing about the other, i.e. `P(A | B) = P(A)`, which means `P(A, B) = P(A) · P(B)`.

---

## Bayes' Theorem

Rearranging the two forms of `P(A, B)` gives:

```text
             P(B | A) · P(A)
P(A | B) = ───────────────────
                 P(B)
```

It lets you **reverse** a conditional probability: from P(evidence | cause), which is often easy to estimate, to P(cause | evidence), which is what you want to know.

### Worked example: a screening test

A disease affects **1%** of a population. A test detects it in **90%** of people who have it, and gives a false positive for **5%** of people who don't. A patient tests positive. How likely is it that they have the disease?

```text
P(D) = 0.01            P(+ | D)  = 0.90     P(+ | not D) = 0.05

P(+) = P(+ | D) P(D) + P(+ | not D) P(not D)
     = 0.90 × 0.01   + 0.05 × 0.99
     = 0.009         + 0.0495           = 0.0585

P(D | +) = P(+ | D) P(D) / P(+) = 0.009 / 0.0585 ≈ 0.154
```

Only about **15%**. Because the disease is rare, false positives from the large healthy group outnumber true positives from the small sick group. Intuition, which tends to say "90%", ignores the **prior** P(D). Rare-class problems in machine learning (fraud, intrusion, rare diseases) behave the same way.

```text
Out of 10,000 people:   100 have the disease  →  90 test positive (true positives)
                      9,900 healthy           → 495 test positive (false positives)
Of the 585 positives, only 90 are sick: 90/585 ≈ 15%
```

---

## Bayes' Theorem as a Classifier

Treat the class **Y** as the "cause" and the attribute values **X = (X₁, ..., X_d)** as the "evidence":

```text
                 P(X | Y) · P(Y)
P(Y | X)  =  ─────────────────────
                     P(X)

 posterior   =   likelihood × prior / evidence
```

| Term | Name | Meaning |
|------|------|---------|
| `P(Y | X)` | **Posterior** | Probability of the class after seeing the record |
| `P(Y)` | **Prior** | How common the class is before seeing the record |
| `P(X | Y)` | **Likelihood** (class-conditional probability) | How typical these attribute values are for this class |
| `P(X)` | **Evidence** | How common these attribute values are overall |

### The decision rule

Compute the posterior for every class and predict the largest:

```text
ŷ = argmax over classes y of  P(y | X)  =  argmax  P(X | y) · P(y) / P(X)
```

P(X) is the **same for every class**, so it can't change which class wins. Drop it:

```text
ŷ = argmax over y of  P(X | y) · P(y)
```

If you want actual probabilities rather than just the winning class, normalize the scores so they sum to 1 (dividing by their sum is the same as dividing by P(X)).

---

## The Catch: Estimating P(X | Y)

Priors are easy: `P(Y = y) = (records of class y) / (all records)`.

The likelihood is the hard part. With d attributes, `P(X | Y)` is the probability of an entire **combination** of values. With 10 binary attributes there are 2¹⁰ = 1,024 combinations per class; with 30 attributes, over a billion. Most combinations never appear in the training data, so you can't estimate their probability by counting.

```text
P(Weather = Rain, Departure = Late, Day = Friday, Season = Winter, ... | Late = Yes) = ?
→ probably zero matching records in the training set
```

Two ways out:

| Approach | Idea | Lesson |
|----------|------|--------|
| **Naive Bayes** | Assume the attributes are **conditionally independent given the class**, so the joint likelihood factors into one simple term per attribute | [07-02](07-02-naive-bayes.md) |
| **Bayesian belief networks** | Model only the dependencies that actually exist, with a graph | (beyond this course) |

---

## Why the Probabilistic View Helps

- **Calibrated decisions:** act differently at different confidence levels, or move the decision threshold to trade false positives against false negatives ([08-02](08-02-roc-and-cost-sensitive.md)).
- **Costs:** when a missed fraud costs 50 times more than a false alarm, choose the class that minimizes expected cost, not the most probable one.
- **Priors you can change:** if the class balance in deployment differs from the training data, adjust P(Y) without retraining.

---

## Quick Reference

| Concept | Formula / meaning |
|---------|-------------------|
| Conditional probability | `P(A | B) = P(A, B) / P(B)` |
| Bayes' theorem | `P(A | B) = P(B | A) P(A) / P(B)` |
| Posterior | `P(Y | X)` |
| Likelihood | `P(X | Y)` |
| Prior | `P(Y)` |
| Evidence | `P(X)`: same for all classes, can be ignored when comparing |
| Decision rule | Predict `argmax P(X | y) P(y)` |

## Common Mistakes

- Confusing `P(A | B)` with `P(B | A)` (a 90% detection rate is not a 90% chance of disease).
- Ignoring the prior, especially for rare classes.
- Forgetting that P(X) can be dropped only when **comparing** classes; you still need it (or normalization) to report true probabilities.
- Trying to estimate the full joint `P(X | Y)` by counting, with too many attribute combinations.

---

> **Exercises:** [07 · Bayes & Nearest Neighbors exercises](../02-exercises/07-bayes-knn-exe.md)
>
> **Quiz:** [Module 07 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=07)

---

⬅️ Previous: [06-04: Trees in Practice](06-04-trees-in-practice.md)  
➡️ Next: [07-02: Naive Bayes in Practice](07-02-naive-bayes.md)
