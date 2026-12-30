# 07 · Exercises: Bayes & Nearest Neighbors

> **Notes reference:** [07-01](../01-notes/07-01-bayes-theorem.md) · [07-02](../01-notes/07-02-naive-bayes.md) · [07-03](../01-notes/07-03-k-nearest-neighbors.md)
>
> **Quiz:** [Module 07 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=07)

---

## Q1: Bayes' theorem

40% of the email reaching an inbox is spam. The word "winner" appears in 25% of spam messages and in 2% of legitimate (ham) messages. A new message contains "winner". What is the probability that it's spam?

**Solution**

```text
P(winner) = P(winner | spam) P(spam) + P(winner | ham) P(ham)
          = 0.25 × 0.4 + 0.02 × 0.6 = 0.100 + 0.012 = 0.112

P(spam | winner) = P(winner | spam) P(spam) / P(winner) = 0.100 / 0.112 ≈ 0.893
```

One word moves the estimate from the 40% prior to an 89% posterior. A spam filter combines many such clues, which is exactly what Naive Bayes does.

---

## Q2: The base-rate trap

A bank's fraud detector flags 95% of fraudulent transactions and wrongly flags 1% of legitimate ones. Only 0.2% of transactions are fraudulent.

1. A transaction is flagged. What is the probability that it's fraud?
2. Explain the result by counting what happens to 100,000 transactions.

**Solution**

```text
1. P(fraud | flag) = 0.95 × 0.002 / (0.95 × 0.002 + 0.01 × 0.998)
                   = 0.00190 / (0.00190 + 0.00998)
                   = 0.00190 / 0.01188 ≈ 0.16

2. 100,000 transactions:   200 fraudulent  →  190 flagged
                        99,800 legitimate  →  998 flagged
   Flagged in total: 1,188, of which 190 are fraud → 190 / 1,188 ≈ 16%
```

A detector that's right 95% and 99% of the time still produces **mostly false alarms**, because legitimate transactions outnumber fraud 499 to 1. The 1% false-alarm rate applied to a huge group swamps the 95% hit rate applied to a tiny one.

---

## The Loan Data (for Q3–Q5)

The 12 applicants from exercise sets 05 and 06; the class is **Default** (5 Yes, 7 No).

| # | Employment | Credit | Owns home | Income (k$) | Default |
|---|-----------|--------|-----------|-------------|---------|
| 1 | Salaried | Poor | No | 32 | Yes |
| 2 | Salaried | Good | Yes | 88 | No |
| 3 | Self | Fair | No | 44 | No |
| 4 | Salaried | Fair | Yes | 47 | Yes |
| 5 | Self | Poor | No | 51 | No |
| 6 | Salaried | Poor | No | 28 | Yes |
| 7 | Self | Good | No | 63 | No |
| 8 | Self | Poor | Yes | 41 | Yes |
| 9 | Salaried | Poor | Yes | 36 | Yes |
| 10 | Salaried | Fair | No | 58 | No |
| 11 | Self | Good | Yes | 95 | No |
| 12 | Salaried | Good | No | 72 | No |

---

## Q3: Naive Bayes by hand

Use Naive Bayes on the three categorical attributes to classify a new applicant: **Employment = Self, Credit = Fair, Owns home = Yes**. Give the predicted class and P(Yes | X).

**Solution**

```text
Priors:  P(Yes) = 5/12          P(No) = 7/12

Yes: P(Self | Yes) = 1/5      P(Fair | Yes) = 1/5      P(Own = Yes | Yes) = 3/5
     Score(Yes) = 5/12 × 1/5 × 1/5 × 3/5 = 0.0100

No:  P(Self | No) = 4/7       P(Fair | No) = 2/7       P(Own = Yes | No) = 2/7
     Score(No)  = 7/12 × 4/7 × 2/7 × 2/7 ≈ 0.0272

P(Yes | X) = 0.0100 / (0.0100 + 0.0272) ≈ 0.27   → predict No
```

Two of the three attributes lean toward No: self-employed applicants rarely defaulted (1 of 5), and neither did those with Fair credit (1 of 3). Owning a home points the other way (3/5 vs. 2/7), but not strongly enough to win.

---

## Q4: Zero counts and Laplace smoothing

Now classify **Employment = Self, Credit = Good, Owns home = Yes**.

1. Compute the unsmoothed Score(Yes). What goes wrong?
2. Redo the calculation with Laplace smoothing (keep the priors as they are). Give the predicted class and P(Yes | X).

**Solution**

1. No defaulter had Good credit, so P(Good | Yes) = 0/5 = 0 and **Score(Yes) = 0**, whatever the other attributes say. One unseen combination in 12 records forces total certainty.
2. Laplace adds 1 to each count and the number of attribute values to each denominator (Employment and Owns home have 2 values, Credit has 3):

    ```text
    Yes: P(Self | Yes) = (1+1)/(5+2) = 2/7    P(Good | Yes) = (0+1)/(5+3) = 1/8    P(Own | Yes) = (3+1)/(5+2) = 4/7
         Score(Yes) = 5/12 × 2/7 × 1/8 × 4/7 ≈ 0.0085

    No:  P(Self | No) = (4+1)/(7+2) = 5/9     P(Good | No) = (4+1)/(7+3) = 1/2     P(Own | No) = (2+1)/(7+2) = 1/3
         Score(No)  = 7/12 × 5/9 × 1/2 × 1/3 ≈ 0.0540

    P(Yes | X) = 0.0085 / (0.0085 + 0.0540) ≈ 0.14   → predict No
    ```

    The prediction doesn't change, but now it's a 14% probability rather than an impossible 0%, which is a much more honest estimate from so little data.

---

## Q5: Gaussian likelihoods

Treat Income as normally distributed within each class, using the sample standard deviation.

1. Estimate μ and σ for each class.
2. Compute f(45 | Yes) and f(45 | No), and use Income alone (with the priors) to estimate P(Yes | Income = 45).
3. Combine Income = 45 with the categorical evidence from Q3 (Self, Fair, Owns home = Yes). What is P(Yes | X) now?

**Solution**

```text
1. Yes incomes: 32, 47, 28, 41, 36           μ = 36.8   σ = √(222.8 / 4)  ≈ 7.46
   No incomes:  88, 44, 51, 63, 58, 95, 72   μ ≈ 67.3   σ = √(2131.4 / 6) ≈ 18.85

2. f(45 | Yes) = 1/(√(2π)·7.46)  · e^(−(45 − 36.8)² / (2·7.46²))  ≈ 0.0292
   f(45 | No)  = 1/(√(2π)·18.85) · e^(−(45 − 67.3)² / (2·18.85²)) ≈ 0.0105

   Score(Yes) = 5/12 × 0.0292 ≈ 0.0122      Score(No) = 7/12 × 0.0105 ≈ 0.0061
   P(Yes | Income = 45) ≈ 0.0122 / (0.0122 + 0.0061) ≈ 0.67

3. Multiply each class's categorical score from Q3 by its density:
   Score(Yes) = 0.0100 × 0.0292 ≈ 2.92 × 10⁻⁴
   Score(No)  = 0.0272 × 0.0105 ≈ 2.86 × 10⁻⁴
   P(Yes | X) ≈ 0.51
```

The categorical attributes point toward No (0.27) and an income of 45k points toward Yes (0.67). Naive Bayes multiplies the evidence, and here the two pulls almost cancel out. The densities are not probabilities, but because the same x is used for both classes they compare correctly.

---

## Q6: k-NN and the choice of k

Customers rated two product features on a 1–10 scale. Seven past customers are labeled + (bought the premium plan) or − (didn't). Classify the query **Q = (5, 5)** with Euclidean distance.

| Point | A | B | C | D | E | F | G |
|-------|---|---|---|---|---|---|---|
| (x₁, x₂) | (4, 6) | (6, 3) | (8, 5) | (2, 4) | (5, 9) | (9, 7) | (1, 1) |
| Class | − | + | + | − | − | + | − |

1. Predict with k = 1, 3, and 5 (majority vote).
2. Repeat k = 3 and k = 5 with distance-weighted voting, w = 1/d².

**Solution**

```text
Distances from Q, nearest first:
   A  d = √2  ≈ 1.41  (−)      B  d = √5  ≈ 2.24  (+)      C  d = 3.00  (+)
   D  d = √10 ≈ 3.16  (−)      E  d = 4.00 (−)             F  d = √20 ≈ 4.47  (+)
   G  d = √32 ≈ 5.66  (−)

1. k = 1:  {A}             → −
   k = 3:  {A, B, C}       → 2 + vs 1 − → +
   k = 5:  {A, B, C, D, E} → 2 + vs 3 − → −

2. Weights 1/d²:  A 0.500   B 0.200   C 0.111   D 0.100   E 0.063
   k = 3:  − : 0.500              + : 0.200 + 0.111 = 0.311  → −
   k = 5:  − : 0.500 + 0.100 + 0.063 = 0.663     + : 0.311  → −
```

With plain voting the prediction **flips** as k changes: −, +, −. A is much closer than anything else, so weighting by distance gives it the most say and makes the answer stable across k. In practice k is chosen by cross-validation, and an odd k avoids ties between two classes.

---

## Q7: Scaling decides the neighbor

A query applicant is 30 years old and earns $50,000. Two training applicants: P is 52 and earns $53,000 (class No); R is 31 and earns $75,000 (class Yes). Use 1-NN.

1. Which is nearer with raw values?
2. Min-max scale age over 20–60 and income over $20,000–$120,000, then decide again.

**Solution**

```text
1. Raw:     d(Q, P) = √(22² + 3,000²)  ≈ 3,000.1
            d(Q, R) = √(1² + 25,000²)  ≈ 25,000.0     → P (No)

2. Scaled:  Q = (0.25, 0.30)   P = (0.80, 0.33)   R = (0.275, 0.55)
            d(Q, P) = √(0.55² + 0.03²)   ≈ 0.551
            d(Q, R) = √(0.025² + 0.25²)  ≈ 0.251      → R (Yes)
```

With raw values, income differences run into the thousands while age differences are in the tens, so age has almost no influence: the 22-year age gap adds only 0.08 to P's distance. After scaling, both attributes get a say and the prediction flips. k-NN has no training step to learn which attributes matter, so **scale before you measure distance**.

---

## Q8: Concepts

Answer briefly.

1. Why is Naive Bayes "naive", and what happens if the same attribute is accidentally included twice?
2. Why is k-NN called a lazy learner, and where does it spend its computing time?
3. Which of the two copes better with many irrelevant attributes, and why?
4. Why can Naive Bayes rank records well even when its probability estimates are poor?

**Solution**

| # | Answer |
|---|--------|
| 1 | It assumes attributes are conditionally independent given the class. A duplicated attribute is multiplied in twice, so its evidence is **double counted** and the probabilities become over-confident. |
| 2 | It builds no model: "training" just stores the data. All the work happens at prediction time, when it computes the distance from the query to every training record. |
| 3 | **Naive Bayes.** An irrelevant attribute has similar likelihoods in every class, so it barely changes the product. In k-NN it adds noise to **every** distance. |
| 4 | Classification only needs the right class to have the largest score. Over-confident probabilities (0.99 instead of 0.8) still put the classes in the right order. |

---

⬅️ Previous: [06 · Exercises: Decision Trees](06-decision-trees-exe.md)  
➡️ Next: [08 · Exercises: Evaluation & Overfitting](08-evaluation-exe.md)
