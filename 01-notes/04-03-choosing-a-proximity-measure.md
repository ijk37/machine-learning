# 04-03: Choosing a Proximity Measure

The previous two lessons gave you a toolbox; this one is about picking the right tool. The choice matters more than most people expect: k-NN, clustering, and similarity search can give completely different answers on the same data depending on the measure. The right measure follows from two questions: **what type of data is this**, and **what does "similar" mean for this problem**?

---

## Decision Guide

```text
What kind of attributes?
│
├── Dense numeric ──► scaled? ──no──► scale first (min-max or z-score)
│                        │
│                       yes ──► Euclidean (default) / Manhattan (robust, grid) / Supremum (worst case)
│
├── Binary ──► is a 0 informative?
│                ├── yes (symmetric: yes/no answers)       ──► SMC
│                └── no  (asymmetric: presence/absence)   ──► Jaccard
│
├── Sets (baskets, tags) ───────────────────────────────────► Jaccard
│
├── Sparse counts (documents) ──► length shouldn't matter ──► Cosine
│
├── Attributes vs. attributes (redundancy) ─────────────────► Correlation
│
└── Mixed types ────────────────────────────────────────────► combine per-attribute similarities
```

---

## Matching the Measure to the Meaning

The data type narrows the choice; the problem decides it.

| Situation | What "similar" should mean | Measure |
|-----------|----------------------------|---------|
| Patients described by lab values | Close values on every test | Euclidean on standardized values |
| Delivery addresses on a city grid | Driving distance | Manhattan |
| Manufactured parts, tolerance check | No dimension too far off | Supremum |
| News articles | Same topic, regardless of length | Cosine on term vectors |
| Shoppers | Bought the same things | Jaccard on item sets |
| Survey answers (yes/no to each question) | Answered the same way | SMC |
| Two sensors over time | Rise and fall together | Correlation |

### Magnitude or shape?

Two customers' monthly spending:

```text
          Jan  Feb  Mar  Apr
Alex       10   20   10   20
Blake     100  200  100  200
```

- **Euclidean** says they're very different (Blake spends ten times as much).
- **Cosine** and **correlation** say they're identical (same pattern, different scale).

Neither is wrong. If you're grouping customers by **budget**, use Euclidean. If you're grouping by **seasonal pattern**, use cosine or correlation.

---

## Mixed Attribute Types

Real records mix numeric, ordinal, nominal, and binary attributes. A standard approach (Gower's similarity) is:

1. Compute a similarity **per attribute**, each on a 0–1 scale:
    - **Numeric:** `1 − |x − y| / range`
    - **Ordinal:** map to ranks, then treat as numeric
    - **Nominal:** 1 if equal, 0 if not
    - **Asymmetric binary:** skip the attribute when both values are 0
2. Average the per-attribute similarities (optionally with weights for important attributes).

**Worked example:** two customers; age ranges over 50 years and income over $100k in the dataset.

```text
Attribute      A          B           per-attribute similarity
Age            30         45          1 − 15/50  = 0.70
Income ($)     50k        80k         1 − 30/100 = 0.70
Plan           Basic      Premium     0          (different)
Owns car       yes        yes         1          (same)

Overall similarity = (0.70 + 0.70 + 0 + 1) / 4 = 0.60
```

Weights let you say which attributes matter more for your problem: `Σ wₖ sₖ / Σ wₖ`.

---

## Things That Break Proximity

| Issue | Symptom | Fix |
|-------|---------|-----|
| Unscaled attributes | One attribute decides every distance | Normalize or standardize |
| Irrelevant attributes | Neighbors are "close" for meaningless reasons | Feature selection ([03-04](03-04-dimensionality-and-feature-selection.md)) |
| Very many dimensions | All distances look alike | Reduce dimensions; prefer cosine for sparse data |
| Correlated attributes | One underlying factor is counted several times | Drop duplicates, use PCA, or Mahalanobis distance |
| Missing values | Can't compute the difference | Compute over the attributes both records have, then rescale |
| One-hot columns mixed with numeric ones | Categorical mismatches weigh √2 regardless of importance | Weight them, or use a mixed-type measure |

> [!IMPORTANT]
> Choosing a proximity measure is a **modeling decision**, not a technicality. Write down which measure you used and why, just as you would for the algorithm itself.

---

## Quick Reference

| Data | Default measure |
|------|-----------------|
| Dense numeric (scaled) | Euclidean |
| Numeric, robust to outliers | Manhattan |
| Symmetric binary | SMC |
| Asymmetric binary, sets | Jaccard |
| Documents, sparse counts | Cosine |
| Pattern vs. magnitude | Correlation / cosine (pattern), Euclidean (magnitude) |
| Mixed types | Per-attribute similarity, averaged (Gower) |

## Common Mistakes

- Picking Euclidean distance by habit for every dataset.
- Forgetting that pattern-based and magnitude-based measures answer different questions.
- Letting one-hot encoded nominal attributes swamp a few numeric ones (or vice versa).
- Including ID-like or irrelevant attributes in the distance.
- Not documenting the measure, so nobody can reproduce or question the result.

---

> **Exercises:** [04 · Similarity & Distance exercises](../02-exercises/04-similarity-exe.md)
>
> **Quiz:** [Module 04 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=04)
>
> **Project:** [03 · Similarity Search](../04-projects/03-similarity-search/README.md)

---

⬅️ Previous: [04-02: Similarity: Binary, Sets & Vectors](04-02-similarity-measures.md)  
➡️ Next: [05-01: The Classification Task](05-01-classification-task.md)
