# 04-02: Similarity: Binary, Sets & Vectors

Distances work well for dense numeric data, but much real data is binary (bought / didn't buy), set-valued (the words in an email), or a sparse vector of counts. For those, **similarity** measures fit better: they're large (often 1) when records are alike and small (often 0) when they aren't. This lesson covers the simple matching coefficient, the Jaccard coefficient, the inner product, cosine similarity, and correlation.

---

## Binary Data: Counting Matches

For two binary vectors x and y, count the four kinds of position:

| | y = 1 | y = 0 |
|---|---|---|
| **x = 1** | M₁₁ (both 1) | M₁₀ |
| **x = 0** | M₀₁ | M₀₀ (both 0) |

### Simple Matching Coefficient (SMC)

```text
SMC = (M₁₁ + M₀₀) / (M₁₁ + M₁₀ + M₀₁ + M₀₀)  =  matches / all attributes
```

SMC counts **both** kinds of agreement. Use it for **symmetric** binary attributes, where 0 and 1 are equally informative: yes/no survey answers, or "smoker / non-smoker".

### Jaccard Coefficient

```text
J = M₁₁ / (M₁₁ + M₁₀ + M₀₁)          (0-0 matches are ignored)
```

Jaccard ignores shared absences. Use it for **asymmetric** binary attributes, where only presence matters: items in a basket, words in a document, symptoms a patient has.

### Worked example

```text
x = 1 0 1 0 0 1 0 0 0 1
y = 1 0 0 0 0 1 1 0 0 0

M₁₁ = 2   (positions 1 and 6)
M₁₀ = 2   (positions 3 and 10)
M₀₁ = 1   (position 7)
M₀₀ = 5   (the rest)

SMC = (2 + 5) / 10 = 0.70
J   =  2 / (2 + 2 + 1) = 2 / 5 = 0.40
```

SMC says these vectors are fairly similar; Jaccard says they aren't. Which is right depends on what a 0 means.

> [!TIP]
> Picture two supermarket customers. Out of 20,000 products, each bought 10, and they have none in common. SMC is (0 + 19,980) / 20,000 = 0.999, "almost identical", because they both skipped the same 19,980 items. Jaccard is 0, which is the sensible answer. **Shared absences say almost nothing about baskets.**

### Jaccard for sets

The same idea written with sets: the size of the intersection over the size of the union.

```text
J(A, B) = |A ∩ B| / |A ∪ B|

A = {coffee, milk, sugar}    B = {coffee, milk, bread, jam}
A ∩ B = {coffee, milk}  (2)   A ∪ B = {coffee, milk, sugar, bread, jam}  (5)
J = 2/5 = 0.40
```

---

## Vectors: Inner Product and Cosine

### Inner (dot) product

```text
x · y = Σₖ xₖ yₖ
```

It grows when both vectors are large in the same positions, so it reflects both **magnitude and direction**. It's also the core operation of linear models (`wᵀx`, [09-04](09-04-linear-discriminants-and-perceptron.md)) and of every neuron in a neural network ([10-01](10-01-neurons-and-perceptrons.md)).

The **length** (norm) of a vector is `‖x‖ = √(x · x)`.

### Cosine similarity

Divide the dot product by both lengths, so only the **angle** between the vectors matters:

```text
cos(x, y) = (x · y) / (‖x‖ · ‖y‖)
```

| Value | Meaning |
|-------|---------|
| 1 | Same direction (one is a positive multiple of the other) |
| 0 | Perpendicular: no terms in common |
| −1 | Opposite directions (only possible with negative values) |

For non-negative data such as word counts, cosine is between 0 and 1.

### Worked example: two documents

Term counts over the vocabulary *(data, game, model, learn, score, tree)*:

```text
d₁ = (2, 0, 1, 3, 0, 1)
d₂ = (1, 1, 0, 2, 0, 0)

d₁ · d₂ = 2·1 + 0·1 + 1·0 + 3·2 + 0·0 + 1·0 = 8
‖d₁‖ = √(4 + 0 + 1 + 9 + 0 + 1) = √15 ≈ 3.873
‖d₂‖ = √(1 + 1 + 0 + 4 + 0 + 0) = √6  ≈ 2.449

cos(d₁, d₂) = 8 / (3.873 × 2.449) ≈ 8 / 9.487 ≈ 0.843
```

### Why cosine ignores length

Make a document that's just d₁ written out twice: `2·d₁ = (4, 0, 2, 6, 0, 2)`.

```text
cos(d₁, 2·d₁) = 1.0         (identical topic)
Euclidean(d₁, 2·d₁) = ‖d₁‖ ≈ 3.873      (looks different!)
```

A long article and a short summary of it point in the same direction; only their lengths differ. That's exactly why cosine is the standard for documents.

| Measure | Looks at |
|---------|----------|
| Euclidean distance | Magnitude **and** direction |
| Inner product | Magnitude **and** direction |
| Cosine similarity | **Direction only** |

---

## Correlation

**Pearson correlation** measures how well two attributes follow a straight-line relationship:

```text
r(x, y) = covariance(x, y) / (std(x) · std(y))          −1 ≤ r ≤ 1
```

It's the cosine similarity of the two vectors **after subtracting each one's mean**. For `x = (1, 2, 3, 4, 5)` and `y = (2, 4, 5, 4, 5)`, r ≈ 0.77: a fairly strong positive linear relationship.

- r = +1: perfect increasing line; r = −1: perfect decreasing line; r = 0: no **linear** relationship.
- ⚠ r = 0 doesn't mean "unrelated". `y = x²` over symmetric x values has r = 0 but a perfect relationship.

Correlation is most often used between **attributes** (to find redundant ones, [03-04](03-04-dimensionality-and-feature-selection.md)), while the other measures in this lesson compare **records**.

---

## Converting Between Similarity and Distance

| From | To | Common conversion |
|------|----|-------------------|
| Similarity s in [0, 1] | Distance | `d = 1 − s` |
| Distance d ≥ 0 | Similarity | `s = 1 / (1 + d)`, or `s = e^(−d)` |

---

## Quick Reference

| Measure | Formula | Use for |
|---------|---------|---------|
| SMC | `(M₁₁ + M₀₀) / all` | Symmetric binary |
| Jaccard | `M₁₁ / (M₁₁ + M₁₀ + M₀₁)` = `|A∩B| / |A∪B|` | Asymmetric binary, sets, baskets |
| Inner product | `Σ xₖyₖ` | Magnitude + direction; linear models |
| Cosine | `x·y / (‖x‖‖y‖)` | Documents, sparse vectors |
| Correlation | `cov / (σₓσᵧ)` | Linear relationship between attributes |

## Common Mistakes

- Using SMC on basket or document data; shared zeros make everything look similar.
- Forgetting that cosine ignores magnitude: x and 2x have cosine 1.
- Mixing up the denominators: SMC divides by **all** positions; Jaccard drops M₀₀.
- Reading r = 0 as "no relationship" rather than "no linear relationship".
- Treating a similarity as a distance (bigger is better for one, worse for the other).

---

> **Exercises:** [04 · Similarity & Distance exercises](../02-exercises/04-similarity-exe.md)
>
> **Quiz:** [Module 04 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=04)
>
> **Project:** [03 · Similarity Search](../04-projects/03-similarity-search/README.md)

---

⬅️ Previous: [04-01: Distance Measures](04-01-distance-measures.md)  
➡️ Next: [04-03: Choosing a Proximity Measure](04-03-choosing-a-proximity-measure.md)
