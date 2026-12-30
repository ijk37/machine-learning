# 04 · Exercises: Similarity & Distance

> **Notes reference:** [04-01](../01-notes/04-01-distance-measures.md) · [04-02](../01-notes/04-02-similarity-measures.md) · [04-03](../01-notes/04-03-choosing-a-proximity-measure.md)
>
> **Quiz:** [Module 04 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=04)

---

## Q1: Minkowski distances

For **a = (3, 7, 2, 9)** and **b = (6, 3, 2, 5)**, compute the city block, Euclidean, and supremum distances.

**Solution**

```text
|aₖ − bₖ|:  3   4   0   4

City block (L1):  3 + 4 + 0 + 4                = 11
Euclidean (L2):   √(9 + 16 + 0 + 16) = √41     ≈ 6.403
Supremum (L∞):    max(3, 4, 0, 4)              = 4
```

As always, L1 ≥ L2 ≥ L∞.

---

## Q2: SMC vs. Jaccard

Two shoppers' purchases over twelve products (1 = bought):

```text
x = 0 1 1 0 0 0 1 0 0 1 0 0
y = 0 1 0 0 0 0 1 1 0 0 0 0
```

1. Compute M₁₁, M₁₀, M₀₁, M₀₀.
2. Compute SMC and the Jaccard coefficient.
3. Which is the right measure here, and why?

**Solution**

```text
1. M₁₁ = 2  (products 2 and 7)
   M₁₀ = 2  (products 3 and 10)
   M₀₁ = 1  (product 8)
   M₀₀ = 12 − 5 = 7

2. SMC = (2 + 7) / 12 = 0.75
   J   = 2 / (2 + 2 + 1) = 0.40
```

3. **Jaccard.** Purchase data is asymmetric binary: two shoppers who both skipped a product tell you almost nothing about each other. SMC's 0.75 is inflated by the 7 shared zeros, and in a real store with thousands of products it would approach 1 for almost any pair.

---

## Q3: Cosine similarity

Term counts over the vocabulary *(model, goal, data, team, tree, error)*:

```text
d₁ = (1, 0, 3, 0, 2, 1)
d₂ = (0, 2, 1, 0, 1, 0)
```

1. Compute cos(d₁, d₂).
2. d₃ = (2, 0, 6, 0, 4, 2). Compute cos(d₁, d₃) and the Euclidean distance between d₁ and d₃. What does this show?

**Solution**

```text
1. d₁ · d₂ = 1·0 + 0·2 + 3·1 + 0·0 + 2·1 + 1·0 = 5
   ‖d₁‖ = √(1 + 0 + 9 + 0 + 4 + 1) = √15 ≈ 3.873
   ‖d₂‖ = √(0 + 4 + 1 + 0 + 1 + 0) = √6  ≈ 2.449
   cos = 5 / (3.873 × 2.449) ≈ 5 / 9.487 ≈ 0.527

2. d₃ = 2·d₁, so cos(d₁, d₃) = 1.0
   Euclidean(d₁, d₃) = ‖d₃ − d₁‖ = ‖d₁‖ ≈ 3.873
```

Cosine looks only at **direction**: d₃ is d₁ written twice as long, with exactly the same word proportions. Euclidean distance sees them as far apart because of the difference in length. For comparing documents by topic, cosine is the right choice.

---

## Q4: Jaccard on sets

Three shopping baskets:

```text
A = {eggs, flour, milk, sugar}
B = {flour, milk, butter}
C = {eggs, bacon, coffee, milk, bread}
```

Compute J(A, B), J(A, C), J(B, C). Which pair is most similar?

**Solution**

```text
J(A, B): A ∩ B = {flour, milk} (2);   A ∪ B = {eggs, flour, milk, sugar, butter} (5)       → 2/5 = 0.40
J(A, C): A ∩ C = {eggs, milk} (2);    A ∪ C = 7 items                                       → 2/7 ≈ 0.286
J(B, C): B ∩ C = {milk} (1);          B ∪ C = 7 items                                       → 1/7 ≈ 0.143
```

**A and B** are most similar: both look like baking baskets.

---

## Q5: Units decide the neighbor

A query person Q is 171 cm tall and weighs 72 kg. Two candidates: P = (170 cm, 65 kg) and R = (180 cm, 71 kg).

1. Using Euclidean distance with height in **cm**, which candidate is nearer?
2. Repeat with height in **meters**.
3. Min-max scale with height range 1.50–2.00 m and weight range 45–95 kg. Which is nearer now?

**Solution**

```text
1. cm:   d(Q, P) = √(1² + 7²)    = √50    ≈ 7.07
         d(Q, R) = √(9² + 1²)    = √82    ≈ 9.06      → P is nearer

2. m:    d(Q, P) = √(0.01² + 7²) ≈ 7.00
         d(Q, R) = √(0.09² + 1²) ≈ 1.00               → R is nearer

3. Q = (0.42, 0.54)   P = (0.40, 0.40)   R = (0.60, 0.52)
         d(Q, P) = √(0.02² + 0.14²) ≈ 0.141
         d(Q, R) = √(0.18² + 0.02²) ≈ 0.181           → P is nearer
```

Changing **units** alone flipped the answer: in meters, height differences shrink to almost nothing and weight decides everything. Scaling gives each attribute a comparable say and removes the dependence on the choice of units.

---

## Q6: Pick the measure

Choose a proximity measure for each situation and justify it.

1. Recommending news articles similar to one a reader just finished.
2. Matching job applicants on yes/no answers to 20 screening questions.
3. Finding patients with similar lab results (glucose, cholesterol, blood pressure).
4. Comparing two stocks' daily price movements.
5. Finding users who follow the same accounts on a social network.

**Solution**

| # | Measure | Why |
|---|---------|-----|
| 1 | Cosine on term vectors | Topic matters, not article length; data is sparse |
| 2 | SMC | Symmetric binary: answering "no" to the same question is genuine agreement |
| 3 | Euclidean on standardized values | Dense numeric; standardize so cholesterol's large numbers don't dominate |
| 4 | Correlation | The **pattern** of ups and downs matters, not the price level |
| 5 | Jaccard on follow sets | Asymmetric: not following the same millions of accounts means nothing |

---

## Q7: Mixed attributes

Compare two customers using per-attribute similarities averaged equally. In the dataset, age spans 60 years and the loyalty tier (Bronze < Silver < Gold < Platinum < Diamond) has 5 levels, coded 0–4.

| Attribute | Customer 1 | Customer 2 |
|-----------|-----------|-----------|
| Age | 34 | 52 |
| Tier | Gold (2) | Silver (1) |
| Preferred channel | Online | In store |
| Newsletter subscriber | Yes | Yes |

Use rank range 4 for the tier. Compute the overall similarity.

**Solution**

```text
Age:        1 − |34 − 52| / 60 = 1 − 0.30 = 0.70
Tier:       1 − |2 − 1| / 4    = 1 − 0.25 = 0.75     (ordinal → ranks, then numeric)
Channel:    different nominal values         = 0
Newsletter: same (yes, yes)                  = 1     (a symmetric yes/no here)

Overall = (0.70 + 0.75 + 0 + 1) / 4 = 2.45 / 4 ≈ 0.61
```

If the newsletter attribute were treated as **asymmetric** (only "yes" counts), a no–no pair would be skipped instead of scoring 1.

---

## Q8: Metric properties

1. Show that Euclidean distance satisfies the triangle inequality for x = (0, 0), y = (3, 0), z = (3, 4).
2. A "distance" is defined as d(x, y) = (number of items in x but not in y). Which metric property does it break?

**Solution**

```text
1. d(x, z) = √(9 + 16) = 5
   d(x, y) + d(y, z) = 3 + 4 = 7
   5 ≤ 7 ✓   (the direct route is never longer than the detour)
```

2. **Symmetry.** With x = {a, b, c} and y = {a}, d(x, y) = 2 but d(y, x) = 0. It also breaks positivity, since d(y, x) = 0 even though y ≠ x. The symmetric difference, |x − y| + |y − x|, fixes both.

---

⬅️ Previous: [03 · Exercises: Data Preprocessing](03-preprocessing-exe.md)  
➡️ Next: [05 · Exercises: Rule-Based Classification](05-rule-based-exe.md)
