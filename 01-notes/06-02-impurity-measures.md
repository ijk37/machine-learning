# 06-02: Impurity: Entropy, Gini & Error

Hunt's algorithm needs a way to rank candidate splits. The guiding idea is simple: a good split produces children that are **purer** than the parent, meaning each child is dominated by one class. This lesson defines the three standard **impurity measures** (entropy, Gini index, and classification error), shows how they behave, and works through the numbers you'll compute again and again.

---

## Purity and Impurity

```text
 Node A: ● ● ● ● ● ● ● ●     all one class    → PURE (impurity 0)    easy to label
 Node B: ● ● ● ● ● ● ○ ○     mostly one class → low impurity
 Node C: ● ● ● ● ○ ○ ○ ○     50/50            → MAXIMUM impurity      hardest to label
```

Every measure below is computed from the class proportions in a node. Let **pᵢ** be the fraction of records at the node that belong to class i, and c the number of classes.

---

## The Three Measures

| Measure | Formula | Pure node | Maximum (2 classes, 50/50) | Maximum (c classes) |
|---------|---------|-----------|----------------------------|---------------------|
| **Entropy** | `−Σ pᵢ log₂ pᵢ` | 0 | 1 | log₂ c |
| **Gini index** | `1 − Σ pᵢ²` | 0 | 0.5 | 1 − 1/c |
| **Classification error** | `1 − maxᵢ pᵢ` | 0 | 0.5 | 1 − 1/c |

Convention: `0 · log₂ 0 = 0` (a class with no records contributes nothing).

> [!TIP]
> Calculators rarely have a log₂ key. Use `log₂ x = ln x / ln 2 = log₁₀ x / log₁₀ 2`.

### Entropy

Entropy comes from information theory: it's the average number of **bits** needed to encode the class of a record drawn from the node. A pure node needs 0 bits (you already know the answer); a 50/50 node needs 1 full bit.

### Gini index

The probability that two records drawn at random (with replacement) from the node belong to **different** classes. It needs no logarithms, so it's slightly cheaper to compute. CART uses it.

### Classification error

The fraction of records that would be misclassified if the node predicted its majority class. Intuitive, but it's less sensitive to changes in the class proportions, so it's rarely used to choose splits.

---

## Worked Values: A Node with 8 Records

| Class counts (C1, C2) | p₁, p₂ | Entropy | Gini | Error |
|-----------------------|--------|---------|------|-------|
| (0, 8) | 0, 1 | 0 | 0 | 0 |
| (1, 7) | 0.125, 0.875 | 0.544 | 0.219 | 0.125 |
| (2, 6) | 0.25, 0.75 | 0.811 | 0.375 | 0.250 |
| (3, 5) | 0.375, 0.625 | 0.954 | 0.469 | 0.375 |
| (4, 4) | 0.5, 0.5 | 1.000 | 0.500 | 0.500 |

**Computing the (2, 6) row step by step:**

```text
p₁ = 2/8 = 0.25,   p₂ = 6/8 = 0.75

Entropy = −(0.25 log₂ 0.25 + 0.75 log₂ 0.75)
        = −(0.25 × (−2) + 0.75 × (−0.415))
        = 0.5 + 0.311 = 0.811

Gini    = 1 − (0.25² + 0.75²) = 1 − (0.0625 + 0.5625) = 0.375

Error   = 1 − max(0.25, 0.75) = 0.25
```

**The churn data's root node** (4 Yes, 6 No; p = 0.4, 0.6):

```text
Entropy = −(0.4 log₂ 0.4 + 0.6 log₂ 0.6) = 0.529 + 0.442 = 0.971
Gini    = 1 − (0.16 + 0.36) = 0.48
Error   = 1 − 0.6 = 0.4
```

---

## How the Measures Compare

For a two-class node, plotted against p (the fraction in class 1):

```text
impurity
 1.0 ┤             ●●●●●                Entropy (peaks at 1.0)
     │         ●●●       ●●●
     │       ●               ●
 0.5 ┤     ●   ◆◆◆◆◆◆◆◆◆◆◆◆◆   ●        Gini (peaks at 0.5, rounded)
     │    ●  ◆◆   ▲▲▲▲▲▲▲   ◆◆  ●       Error (peaks at 0.5, a sharp tent)
     │   ● ◆◆  ▲▲▲       ▲▲▲  ◆◆ ●
     │  ●◆ ▲▲▲               ▲▲▲ ◆●
 0.0 ●◆▲───────────────────────────▲◆●
     0               0.5               1.0   p
```

- All three are **0 when the node is pure** and **maximal at 50/50**.
- Entropy and Gini are smooth and strictly concave; they reward any move toward purity. In practice they almost always pick the same split.
- Classification error is linear between its endpoints, so some splits that genuinely improve purity show **no improvement** in error. That's why it's a poor criterion for growing trees, even though it's the measure we ultimately care about.

**Example of error's blind spot:** a parent with (4, 4) split into children (3, 1) and (1, 3):

```text
Parent error = 0.5
Children: each error = 0.25 → weighted error = 0.25  (improved)

Now the split (4, 2) and (0, 2) of the same parent:
  errors 2/6 and 0 → weighted = (6/8)(1/3) + (2/8)(0) = 0.25  (a tie with the first split)

Weighted entropy: first split 0.811, second split (6/8)(0.918) = 0.689
Weighted Gini:    first split 0.375, second split (6/8)(0.444) = 0.333
Entropy and Gini both prefer the second split, which creates a PURE child.
The error measure can't tell the two apart.
```

---

## More Than Two Classes

The formulas don't change; just sum over all classes. A node with counts (2, 3, 5) over three classes:

```text
p = 0.2, 0.3, 0.5
Entropy = −(0.2 log₂ 0.2 + 0.3 log₂ 0.3 + 0.5 log₂ 0.5) = 0.464 + 0.521 + 0.5 = 1.485
Gini    = 1 − (0.04 + 0.09 + 0.25) = 0.62
Error   = 1 − 0.5 = 0.5
```

The maximum possible entropy for 3 classes is log₂ 3 ≈ 1.585, reached at (⅓, ⅓, ⅓).

---

## Quick Reference

| Measure | Formula | 2-class max | Used by |
|---------|---------|-------------|---------|
| Entropy | `−Σ pᵢ log₂ pᵢ` | 1 | ID3, C4.5 (via information gain) |
| Gini | `1 − Σ pᵢ²` | 0.5 | CART |
| Error | `1 − max pᵢ` | 0.5 | Pruning, evaluation |

## Common Mistakes

- Saying entropy's maximum is always 1; it's log₂ c for c classes.
- Forgetting that `0 · log₂ 0` counts as 0, and getting stuck on log₂ 0.
- Mixing natural logs and base-2 logs in the same calculation.
- Using classification error to choose splits; it misses improvements that entropy and Gini detect.
- Computing impurity from raw counts instead of proportions.

---

> **Exercises:** [06 · Decision Trees exercises](../02-exercises/06-decision-trees-exe.md)
>
> **Quiz:** [Module 06 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=06)

---

⬅️ Previous: [06-01: Hunt's Algorithm & Test Conditions](06-01-hunts-algorithm-and-splits.md)  
➡️ Next: [06-03: Gain, Gain Ratio & Gini Split](06-03-choosing-the-best-split.md)
