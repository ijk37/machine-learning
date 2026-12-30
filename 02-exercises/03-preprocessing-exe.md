# 03 · Exercises: Data Preprocessing

> **Notes reference:** [03-01](../01-notes/03-01-aggregation-and-sampling.md) · [03-02](../01-notes/03-02-discretization-and-encoding.md) · [03-03](../01-notes/03-03-normalization-and-transformation.md) · [03-04](../01-notes/03-04-dimensionality-and-feature-selection.md)
>
> **Quiz:** [Module 03 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=03)

---

## Q1: Stratified sampling

A customer table has 10,000 records in three segments: A = 6,000, B = 3,000, C = 1,000. You need a 2% sample.

1. How many records should come from each segment in a proportional stratified sample?
2. In a simple random sample of 200, how many C records do you *expect*? Why might a particular sample contain far fewer?
3. When would you deliberately take **equal** numbers from each segment?

**Solution**

```text
1. A: 6,000 × 0.02 = 120     B: 3,000 × 0.02 = 60     C: 1,000 × 0.02 = 20     (total 200)

2. Expected C records = 200 × (1,000 / 10,000) = 20
```

The expectation is 20, but any one random sample can land well below or above it by chance. Stratification guarantees exactly 20.

3. When the small segment is the one you most need to model (a rare class for a classifier, say). Equal allocation gives the learner enough examples of it; just remember the sample no longer reflects the real proportions, so test on data with the true class balance ([08-02](../01-notes/08-02-roc-and-cost-sensitive.md)).

---

## Q2: Binning

Ages of twelve customers: `4, 8, 9, 15, 21, 21, 24, 25, 26, 28, 29, 34`.

1. Discretize into **4 equal-width** bins. Give the boundaries and the bin of every value.
2. Discretize into **3 equal-frequency** bins.
3. A new customer aged 95 joins and you redo the equal-width binning. What happens?

**Solution**

```text
1. width = (34 − 4) / 4 = 7.5
   Bin 1: [4, 11.5)    → 4, 8, 9                    (3)
   Bin 2: [11.5, 19)   → 15                         (1)
   Bin 3: [19, 26.5)   → 21, 21, 24, 25, 26         (5)
   Bin 4: [26.5, 34]   → 28, 29, 34                 (3)

2. 12 values / 3 bins = 4 per bin
   Bin 1: 4, 8, 9, 15      Bin 2: 21, 21, 24, 25      Bin 3: 26, 28, 29, 34
```

```text
3. width = (95 − 4) / 4 = 22.75
   Bin 1: [4, 26.75)      → 4, 8, 9, 15, 21, 21, 24, 25, 26   (9)
   Bin 2: [26.75, 49.5)   → 28, 29, 34                        (3)
   Bin 3: [49.5, 72.25)   → (empty)
   Bin 4: [72.25, 95]     → 95                                (1)
```

One outlier collapses most of the data into a single bin and leaves another empty. Equal-frequency binning would just put 95 in the top bin.

---

## Q3: Encoding

A dataset has `Payment ∈ {Card, Cash, Transfer, Wallet}` and `Satisfaction ∈ {Low, Medium, High}`.

1. One-hot encode `Payment = Transfer`. How many columns does `Payment` become?
2. Why not code Payment as 1, 2, 3, 4?
3. How would you encode `Satisfaction` for a neural network?
4. Does a decision tree need either encoding?

**Solution**

```text
1. Payment_Card  Payment_Cash  Payment_Transfer  Payment_Wallet
        0             0               1                 0           → 4 columns
```

2. Integer codes imply an order and spacing (Wallet = 4 × Card; Cash halfway between Card and Transfer) that don't exist. Distance- and weight-based models would learn from that false structure.
3. It's **ordinal**, so map to ranks and scale: Low = 0, Medium = 0.5, High = 1 (one column), keeping the order. One-hot would also work but discards the order.
4. No. Trees split on equality (nominal) or thresholds (ordinal) directly.

---

## Q4: Normalization

Ages in the training data range from 18 to 90.

1. Min-max normalize age 54 to [0, 1] and to [−1, 1].
2. A test customer is 95. What is their normalized value, and is that a problem?
3. Exam scores `48, 52, 60, 64, 76`: compute the z-score of each (population standard deviation).

**Solution**

```text
1. [0, 1]:   (54 − 18) / (90 − 18) = 36 / 72 = 0.50
   [−1, 1]:  0.50 × 2 − 1 = 0.00

2. (95 − 18) / 72 = 77 / 72 ≈ 1.07
```

It falls outside [0, 1] because it's beyond the training range. That's expected and usually fine. Never re-normalize using the test data's own max; that leaks test information and makes the scaling inconsistent. Clip to 1.0 only if the model strictly requires the range.

```text
3. μ = 300 / 5 = 60
   σ = √[(144 + 64 + 0 + 16 + 256) / 5] = √96 ≈ 9.80
   z:  48 → −1.22    52 → −0.82    60 → 0.00    64 → +0.41    76 → +1.63
```

---

## Q5: Find the leak

A team writes this pipeline:

```text
1. Load all 5,000 records.
2. Impute missing incomes with the overall median income.
3. Standardize every numeric column (z-score) using the full dataset.
4. Keep the 10 attributes most correlated with the target.
5. Split 80/20 into training and test sets.
6. Train a model on the training set; report accuracy on the test set.
```

What's wrong, and how should it be reordered?

**Solution**

Steps 2, 3, and 4 all **learn something from the data** (a median, means and standard deviations, a choice of attributes), and they see the test records before the split. Information about the test set leaks into training, so the reported accuracy is optimistic. Step 4 is the most damaging, because it chooses attributes using the test labels.

```text
Correct order:
1. Load the data.
2. Split 80/20 (stratified) FIRST.
3. On the training set only: fit the imputer (median), the scaler (μ, σ), and feature selection.
4. Apply those fitted parameters, unchanged, to the test set.
5. Train on the transformed training set; evaluate once on the transformed test set.
```

With cross-validation, steps 3–5 happen inside every fold.

---

## Q6: Aggregation

A retailer stores one row per store per day: `store, region, date, sales ($), temperature (°C), customers`. You aggregate to one row per region per month.

1. How should each numeric column be aggregated?
2. Give one question the monthly regional table **can't** answer.

**Solution**

```text
sales        → SUM   (additive)
customers    → SUM   (additive count)
temperature  → MEAN  (a level; summing temperatures is meaningless)
```

2. Anything that needs finer detail: *Which weekday is busiest?* *Which individual store is declining?* *How did a single heat wave day affect sales?* Aggregation trades detail for stability and size.

---

## Q7: Dimensionality

1. You cover each attribute's range with 5 bins. How many cells are there with 2, 4, and 8 attributes? With 2,000 records, what happens at 8 attributes?
2. Classify each method as filter, wrapper, or embedded: (a) rank attributes by information gain with the class and keep the top 10; (b) forward selection using cross-validated accuracy of a k-NN model; (c) the attributes a pruned decision tree actually splits on.
3. Why should you standardize before PCA?

**Solution**

```text
1. 2 attributes: 5² = 25 cells     4: 5⁴ = 625     8: 5⁸ = 390,625
   2,000 records over 390,625 cells → at most about 0.5% of cells contain any record.
```

The data is extremely sparse: most regions of the space have no examples at all, which is why distance-based methods and density estimates degrade.

2. (a) **Filter**: scores attributes without training a model. (b) **Wrapper**: uses the model's validated accuracy to search subsets. (c) **Embedded**: selection happens inside training.
3. PCA finds directions of maximum **variance**. An attribute measured in large units (income in dollars) has a huge variance just because of its units and would dominate the first component. Standardizing puts every attribute on equal footing.

---

## Q8: Decimal scaling

Transaction amounts range from −4,820 to 7,365. Apply decimal scaling.

**Solution**

```text
max |v| = 7,365  →  smallest j with 7,365 / 10^j < 1 is j = 4
v′ = v / 10,000:   −4,820 → −0.482      7,365 → 0.7365
```

Every value now lies in (−1, 1), and the transformation is easy to reverse (multiply by 10,000).

---

⬅️ Previous: [02 · Exercises: Data & Data Quality](02-data-exe.md)  
➡️ Next: [04 · Exercises: Similarity & Distance](04-similarity-exe.md)
