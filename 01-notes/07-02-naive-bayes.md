# 07-02: Naive Bayes in Practice

Naive Bayes makes one bold simplification, that attributes are independent of each other once you know the class, and in return it becomes one of the fastest, simplest, and most robust classifiers there is. It trains in a single pass of counting, handles thousands of attributes, copes with missing values, and gives probabilities. It's the classic spam filter. This lesson covers the independence assumption, categorical and continuous likelihoods, the zero-count problem and its fixes, and a complete worked example.

---

## The Naive Assumption

**Conditional independence:** given the class Y, the attributes X₁, ..., X_d are independent. Then the joint likelihood factors into a product:

```text
P(X₁, X₂, ..., X_d | Y) = P(X₁ | Y) · P(X₂ | Y) · ... · P(X_d | Y) = Πᵢ P(Xᵢ | Y)
```

and the classifier becomes:

```text
ŷ = argmax over y of  P(y) · Πᵢ P(Xᵢ | y)
```

Each `P(Xᵢ | y)` involves just **one** attribute, so it can be estimated by simple counting, even with many attributes.

> [!NOTE]
> The assumption is almost always false (in spam, "free" and "prize" tend to appear together). Naive Bayes still classifies well in practice because it only needs the **highest-scoring class** to be right, not the probabilities themselves to be accurate. Its probability estimates are often over-confident, though.

---

## Estimating the Pieces

| Quantity | Estimate |
|----------|----------|
| **Prior** | `P(Y = c) = N_c / N` (records of class c over all records) |
| **Categorical likelihood** | `P(Xᵢ = v | Y = c) = N_ic / N_c` (records of class c with Xᵢ = v, over records of class c) |
| **Continuous likelihood** | A probability density, usually Gaussian (below) |

---

## Worked Example: Will I Be Late?

Twelve past commutes:

| # | Weather | Departure | Late? |
|---|---------|-----------|-------|
| 1 | Rain | Early | No |
| 2 | Rain | Late | Yes |
| 3 | Clear | Early | No |
| 4 | Clear | Late | No |
| 5 | Snow | Late | Yes |
| 6 | Rain | Late | Yes |
| 7 | Clear | Early | No |
| 8 | Snow | Early | Yes |
| 9 | Clear | Late | Yes |
| 10 | Rain | Early | No |
| 11 | Clear | Early | No |
| 12 | Rain | Late | No |

**Step 1: priors.** 5 Yes, 7 No.

```text
P(Yes) = 5/12 ≈ 0.417        P(No) = 7/12 ≈ 0.583
```

**Step 2: likelihood tables** (count within each class):

| Weather | Yes (of 5) | No (of 7) |
|---------|-----------|-----------|
| Rain | 2/5 | 3/7 |
| Clear | 1/5 | 4/7 |
| Snow | 2/5 | **0/7** |

| Departure | Yes (of 5) | No (of 7) |
|-----------|-----------|-----------|
| Early | 1/5 | 5/7 |
| Late | 4/5 | 2/7 |

**Step 3: classify X = (Weather = Rain, Departure = Late).**

```text
Score(Yes) = P(Yes) · P(Rain | Yes) · P(Late | Yes) = 5/12 × 2/5 × 4/5 = 0.1333
Score(No)  = P(No)  · P(Rain | No)  · P(Late | No)  = 7/12 × 3/7 × 2/7 = 0.0714

Predict: Yes
Normalized: P(Yes | X) = 0.1333 / (0.1333 + 0.0714) ≈ 0.65
```

---

## The Zero-Count Problem

Now classify **X = (Snow, Early)**. No "No" commute ever had snow, so P(Snow | No) = 0/7 = 0:

```text
Score(No)  = 7/12 × 0/7 × 5/7 = 0          ← one zero wipes out the whole product
Score(Yes) = 5/12 × 2/5 × 1/5 = 0.0333
→ P(Yes | X) = 1.0, total certainty, from a single missing combination in 12 records
```

A single unseen attribute value forces a probability of exactly zero, no matter how strongly the other attributes point to that class. With many attributes, this happens constantly.

### Laplace smoothing

Add one imaginary record for every value:

```text
P(Xᵢ = v | Y = c) = (N_ic + 1) / (N_c + v)        v = number of distinct values of Xᵢ
```

Weather has v = 3 values, Departure has v = 2. Redo X = (Snow, Early):

```text
P(Snow  | No)  = (0 + 1) / (7 + 3) = 0.100      P(Early | No)  = (5 + 1) / (7 + 2) = 0.667
P(Snow  | Yes) = (2 + 1) / (5 + 3) = 0.375      P(Early | Yes) = (1 + 1) / (5 + 2) = 0.286

Score(No)  = 7/12 × 0.100 × 0.667 = 0.0389
Score(Yes) = 5/12 × 0.375 × 0.286 = 0.0446
→ still Yes, but P(Yes | X) ≈ 0.53: appropriately uncertain
```

### The m-estimate

A more general version that blends the observed frequency with a prior guess p:

```text
P(Xᵢ = v | Y = c) = (N_ic + m·p) / (N_c + m)
```

m is how many "virtual" records the prior is worth. With p = 1/v and m = v, it's exactly Laplace smoothing.

---

## Continuous Attributes: Gaussian Naive Bayes

For a numeric attribute, assume that within each class it follows a normal distribution, and estimate its mean μ and standard deviation σ from that class's records:

```text
P(Xᵢ = x | Y = c) ≈ f(x) = 1 / (√(2π) σ_c) · exp( −(x − μ_c)² / (2σ_c²) )
```

**Example:** commute distance in km. Late commutes: 12, 18, 15, 21, 9 → μ = 15, σ ≈ 4.74. On-time commutes: 4, 7, 5, 9, 6, 8, 3 → μ = 6, σ ≈ 2.16. For a 10 km commute:

```text
f(10 | Yes) = 1/(√(2π)·4.74) · e^(−(10−15)²/(2·4.74²)) ≈ 0.0483
f(10 | No)  = 1/(√(2π)·2.16) · e^(−(10−6)²/(2·2.16²))  ≈ 0.0333
```

These are densities, not probabilities (they can exceed 1), but because the same x is plugged in for every class, they compare correctly in the product. The alternative is to discretize the attribute first ([03-02](03-02-discretization-and-encoding.md)).

---

## Missing Values

Naive Bayes handles them naturally:

- **Training:** a record with a missing value for Xᵢ is simply left out of Xᵢ's counts (it still counts for the other attributes).
- **Classifying:** if a test record is missing Xᵢ, leave that factor out of the product for every class.

---

## Practical Notes

- **Underflow:** multiplying hundreds of small probabilities gives a number too small for a computer to store. Add **logarithms** instead: `log P(y) + Σ log P(xᵢ | y)`. The winner is the same.
- **Text:** for documents, the multinomial variant uses word counts: P(word | class) is the word's share of all words in that class's documents (with Laplace smoothing over the vocabulary). [Project 06](../04-projects/06-naive-bayes-spam-filter/README.md) builds one.

| Strengths | Weaknesses |
|-----------|------------|
| Very fast: one counting pass to train | Correlated attributes are "double counted" |
| Works with little data and many attributes | Probability estimates are often over-confident |
| Robust to noise and irrelevant attributes (their likelihoods are similar across classes) | Zero counts need smoothing |
| Handles missing values | Gaussian assumption may not fit skewed data |

---

## Quick Reference

| Concept | Formula |
|---------|---------|
| Naive Bayes rule | `argmax P(y) Π P(xᵢ | y)` |
| Prior | `N_c / N` |
| Categorical likelihood | `N_ic / N_c` |
| Laplace | `(N_ic + 1) / (N_c + v)` |
| m-estimate | `(N_ic + m p) / (N_c + m)` |
| Gaussian likelihood | `1/(√(2π)σ) · e^(−(x−μ)²/(2σ²))` per class |

## Common Mistakes

- Dividing the likelihood count by N (all records) instead of N_c (records of that class).
- Forgetting the prior in the product.
- Letting a zero count decide the class; always smooth.
- In Laplace smoothing, adding the number of **classes** to the denominator instead of the number of **attribute values**.
- Reading the normalized scores as accurate probabilities; they're useful for ranking, often poorly calibrated.

---

> **Exercises:** [07 · Bayes & Nearest Neighbors exercises](../02-exercises/07-bayes-knn-exe.md)
>
> **Quiz:** [Module 07 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=07)
>
> **Project:** [06 · Naive Bayes Spam Filter](../04-projects/06-naive-bayes-spam-filter/README.md)

---

⬅️ Previous: [07-01: Bayes' Theorem for Classification](07-01-bayes-theorem.md)  
➡️ Next: [07-03: k-Nearest Neighbors](07-03-k-nearest-neighbors.md)
