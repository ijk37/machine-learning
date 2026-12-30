# 06 · Exercises: Decision Trees

> **Notes reference:** [06-01](../01-notes/06-01-hunts-algorithm-and-splits.md) · [06-02](../01-notes/06-02-impurity-measures.md) · [06-03](../01-notes/06-03-choosing-the-best-split.md) · [06-04](../01-notes/06-04-trees-in-practice.md)
>
> **Quiz:** [Module 06 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=06)

---

## The Loan Data

The same 12 applicants as exercise set 05, now with annual income in thousands of dollars. The class attribute is **Default**: five Yes, seven No.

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

## Q1: Node impurity

Compute the entropy, Gini index, and classification error of nodes with these class counts (Yes, No):

(5, 7) · (0, 4) · (1, 2) · (4, 1)

**Solution**

```text
Entropy (5, 7) = −(5/12) log₂(5/12) − (7/12) log₂(7/12) = 0.526 + 0.454 = 0.980
Gini    (5, 7) = 1 − (5/12)² − (7/12)² = 1 − (25 + 49)/144 = 70/144     = 0.486
Error   (5, 7) = 1 − max(5/12, 7/12) = 5/12                             = 0.417
```

| Node (Yes, No) | Entropy | Gini | Error |
|----------------|---------|------|-------|
| (5, 7) | 0.980 | 0.486 | 0.417 |
| (0, 4) | 0 | 0 | 0 |
| (1, 2) | 0.918 | 0.444 | 0.333 |
| (4, 1) | 0.722 | 0.320 | 0.200 |

All three measures agree on the ranking: (0, 4) is pure, and (5, 7) is the closest to a 50/50 mix.

---

## Q2: Information gain at the root

Using entropy, compute the information gain of splitting the root (all 12 records) on Employment, Credit, and Owns home. Which split is best?

**Solution**

```text
Root entropy = 0.980

Credit:      Good (0,4) H = 0      Fair (1,2) H = 0.918      Poor (4,1) H = 0.722
             weighted = 4/12·0 + 3/12·0.918 + 5/12·0.722 = 0 + 0.230 + 0.301 = 0.530
             gain ≈ 0.45

Employment:  Salaried (4,3) H = 0.985      Self (1,4) H = 0.722
             weighted = 7/12·0.985 + 5/12·0.722 = 0.575 + 0.301 = 0.876
             gain = 0.980 − 0.876 = 0.104

Owns home:   Yes (3,2) H = 0.971      No (2,5) H = 0.863
             weighted = 5/12·0.971 + 7/12·0.863 = 0.405 + 0.503 = 0.908
             gain = 0.980 − 0.908 = 0.072
```

**Credit** gives by far the largest gain. Its Good branch is already pure, and its Poor branch is 80% Yes.

---

## Q3: Gini split

Repeat Q2 with the Gini index: compute the weighted Gini of each split. Does the choice change?

**Solution**

```text
Credit:      4/12·0 + 3/12·0.444 + 5/12·0.320 = 0 + 0.111 + 0.133 = 0.244
Employment:  7/12·0.490 + 5/12·0.320          = 0.286 + 0.133     = 0.419
Owns home:   5/12·0.480 + 7/12·0.408          = 0.200 + 0.238     = 0.438
```

The lowest weighted Gini wins, so **Credit** again. It reduces Gini from 0.486 to 0.244. Entropy and Gini usually agree, and they disagree only on close calls.

---

## Q4: Gain ratio and the ID trap

Suppose the applicant number (#1–#12) were included as an attribute.

1. What is the information gain of splitting on it?
2. Compute the gain ratio of ID, Credit, Employment, and Owns home. Which attribute wins under gain and which under gain ratio?

**Solution**

1. Each ID value holds a single record, so every child is pure and the weighted entropy is 0. **gain(ID) = 0.980**, the maximum possible. Plain gain would pick a useless identifier over Credit (0.45).
2. Split info is the entropy of the branch sizes:

    ```text
    Attribute    Branch sizes      Split info            Gain ratio
    ID           12 × 1            log₂ 12 = 3.585       0.980 / 3.585 ≈ 0.273
    Credit       4, 3, 5           1.555                 0.449 / 1.555 ≈ 0.289   ← best
    Employment   7, 5              0.980                 0.104 / 0.980 ≈ 0.106
    Owns home    5, 7              0.980                 0.072 / 0.980 ≈ 0.073
    ```

    Gain ratio puts **Credit** first, but only narrowly ahead of ID. The penalty for many branches works, but it isn't a full defense. C4.5 adds a safeguard (it applies the ratio only to attributes with at least average gain), and the practical fix is simpler still: drop identifiers before training.

---

## Q5: A continuous attribute

Find the best binary split `Income ≤ t` using information gain. Would it beat Credit at the root?

**Solution**

Sort by income and note where the class changes:

```text
Income:  28  32  36  41 │ 44 │ 47 │ 51  58  63  72  88  95
Class:    Y   Y   Y   Y │  N │  Y │  N   N   N   N   N   N
```

Only thresholds at a class change can be optimal, so three candidates need checking (midpoints 42.5, 45.5, and 49):

```text
Income ≤ 42.5:  (4,0) | (1,7)    weighted H = 8/12·0.544              = 0.362    gain ≈ 0.62
Income ≤ 45.5:  (4,1) | (1,6)    weighted H = 5/12·0.722 + 7/12·0.592 = 0.646    gain ≈ 0.33
Income ≤ 49:    (5,1) | (0,6)    weighted H = 6/12·0.650              = 0.325    gain ≈ 0.65   ← best
```

The best split is **Income ≤ 49**, with gain ≈ 0.65, which beats Credit's 0.45. With Income allowed, it would become the root. One caution: a continuous attribute gets to try every threshold (11 here) and keep the best, so its gain on training data is a little optimistic.

---

## Q6: Grow the tree

Using only the three categorical attributes and information gain, grow the full tree with Hunt's algorithm. Stop when a node is pure.

**Solution**

The root is **Credit** (Q2). Its Good branch (0, 4) is pure, so it becomes a leaf, **No**. The other two branches need another split:

```text
Fair node {#3, 4, 10} = (1, 2), H = 0.918
   Owns home:   Yes {#4} (1,0)   No {#3, 10} (0,2)          weighted H = 0               gain = 0.918  ← best
   Employment:  Salaried {#4, 10} (1,1)   Self {#3} (0,1)   weighted H = 2/3·1 = 0.667   gain = 0.252

Poor node {#1, 5, 6, 8, 9} = (4, 1), H = 0.722
   Employment:  Salaried {#1, 6, 9} (3,0)   Self {#5, 8} (1,1)   weighted H = 2/5·1 = 0.400        gain = 0.322  ← best
   Owns home:   Yes {#8, 9} (2,0)   No {#1, 5, 6} (2,1)          weighted H = 3/5·0.918 = 0.551    gain = 0.171
```

The Poor-and-Self node {#5, 8} is still mixed, (1, 1), and only Owns home is left to split it, which separates the two records.

```text
                    Credit?
          ┌────────────┼─────────────┐
        Good          Fair          Poor
         No        Owns home?     Employment?
     (#2,7,11,12)  ┌────┴────┐    ┌─────┴──────┐
                  Yes        No  Salaried     Self
                  Yes        No    Yes      Owns home?
                 (#4)   (#3,10) (#1,6,9)    ┌───┴───┐
                                           Yes      No
                                           Yes      No
                                          (#8)     (#5)
```

The tree classifies all 12 records correctly with 6 leaves, and three of those leaves rest on a single record.

---

## Q7: Pruning

1. Compute the pessimistic error estimate of the Q6 tree with a penalty of Ω = 0.5 per leaf.
2. Prune bottom-up with the same estimate: replace a subtree with a majority-class leaf whenever the leaf's estimate is no worse. What tree results?
3. Three new applicants are held out as a validation set. Use them for reduced-error pruning of the Fair subtree.

| Validation record | Employment | Credit | Owns home | Default |
|-------------------|-----------|--------|-----------|---------|
| V1 | Salaried | Fair | Yes | No |
| V2 | Self | Fair | Yes | No |
| V3 | Salaried | Fair | No | Yes |

**Solution**

1. 0 training errors and 6 leaves: (0 + 6 × 0.5) / 12 = **0.25**.
2. Work from the deepest internal node upward:

    ```text
    Self node {#5, 8}:          subtree (0 + 2×0.5)/2 = 0.50    leaf (1 + 0.5)/2 = 0.75        → keep
    Poor node {#1, 5, 6, 8, 9}: subtree (0 + 3×0.5)/5 = 0.30    leaf "Yes" (1 + 0.5)/5 = 0.30  → no worse: prune
    Fair node {#3, 4, 10}:      subtree (0 + 2×0.5)/3 = 0.33    leaf "No" (1 + 0.5)/3 = 0.50   → keep
    ```

    The pruned tree is `Credit = Good → No`; `Credit = Fair → split on Owns home`; `Credit = Poor → Yes`. It has 4 leaves and 1 training error (#5), so its estimate is (1 + 4 × 0.5) / 12 = 0.25. That's the same as the full tree with two fewer leaves, so Occam's razor prefers it.

3. The Fair subtree predicts Yes when the applicant owns a home and No otherwise. All three validation records go the wrong way, **3 errors**. A single leaf predicting No (the majority at the Fair node) gets V1 and V2 right, **1 error**, so reduced-error pruning **replaces** the subtree with that leaf.

    The pessimistic estimate kept this split because its penalty was too mild for a branch built on one record (#4). Fresh data showed the split doesn't generalize.

---

## Q8: Binary splits on an ordinal attribute

Credit is ordinal (Good > Fair > Poor), and CART allows only binary splits.

1. List the binary groupings that respect the order.
2. Compute the weighted Gini of each and compare it with the 3-way split from Q3.

**Solution**

```text
Order-preserving groupings:
   {Good} vs {Fair, Poor}:   (0,4) | (5,3)    4/12·0 + 8/12·0.469     = 0.313
   {Good, Fair} vs {Poor}:   (1,6) | (4,1)    7/12·0.245 + 5/12·0.320 = 0.276   ← best binary

Not allowed:  {Good, Poor} vs {Fair}  (breaks the order; it would score 0.481 anyway)
3-way split:  0.244
```

The 3-way split has the lowest impurity, and that's always true: merging branches can only mix classes together. So impurity measures favor more branches, which is the same bias that gain ratio corrects. CART accepts a slightly worse first split in exchange for a binary tree, and it can split the Good/Fair side again further down.

---

⬅️ Previous: [05 · Exercises: Rule-Based Classification](05-rule-based-exe.md)  
➡️ Next: [07 · Exercises: Bayes & Nearest Neighbors](07-bayes-knn-exe.md)
