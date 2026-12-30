# 06-04: Trees in Practice

Hunt's algorithm plus a split criterion will happily grow a tree until every leaf is pure, and that tree usually performs **worse** on new data than a smaller one. This lesson covers what practitioners do about it: when to stop growing, how to prune, how trees handle missing values, how the classic algorithms (ID3, C4.5, CART) differ, and the strengths and limits that decide when a tree is the right model.

---

## When to Stop: Pre-Pruning

**Pre-pruning** (early stopping) halts growth before the tree fits the training data perfectly. Typical stopping rules:

| Rule | Stop splitting a node when... |
|------|-------------------------------|
| **Maximum depth** | The node is already at depth d |
| **Minimum records per node** | The node has fewer than m records (e.g., m = 5) |
| **Minimum records per leaf** | A split would create a child with fewer than m records |
| **Minimum gain** | The best split improves impurity by less than a threshold |
| **Purity** | All records are in one class (always applies) |
| **Statistical test** | A chi-square test says the split's improvement could be chance |

Pre-pruning is cheap, but it can stop too early: a split that looks useless now might enable a very useful split below it (the classic example is XOR, where neither attribute helps alone but both together separate the classes perfectly).

---

## Post-Pruning

**Post-pruning** grows the full tree first, then trims it from the bottom up:

```text
1. Grow the tree completely (or nearly).
2. For each internal node, bottom-up:
      estimate the error of the subtree below it
      estimate the error if the subtree were replaced by a single leaf
         (labeled with the majority class of the records that reach it)
      if the leaf's estimated error is no worse → replace the subtree with the leaf
```

How the error is estimated decides the method:

| Method | Error estimate |
|--------|----------------|
| **Reduced-error pruning** | Error on a separate **validation set** held out from training |
| **Pessimistic pruning** (C4.5) | Training error plus a penalty per leaf, `e(T) + Ω × (number of leaves)`, over the number of training records ([08-04](08-04-overfitting-and-model-selection.md)) |
| **Cost-complexity pruning** (CART) | Training error plus α × leaves; the best α is chosen by cross-validation |

Post-pruning usually gives better trees than pre-pruning because it sees the whole tree before deciding, at the cost of growing the full tree first.

```text
 Before pruning                         After pruning
       Contract?                              Contract?
       /       \                              /       \
  Visits?      No                        Visits?      No
  /     \                                /     \
 Yes    Age?                            Yes     No     ← the Age subtree fit single
       / | \                                              records; replaced by a leaf
     Yes No No
```

---

## Missing Values

Trees handle missing values more gracefully than most models:

| Stage | C4.5's approach |
|-------|-----------------|
| **Choosing a split** | Compute the gain using only the records where the attribute is known, then scale it down by the fraction of records that are known |
| **Partitioning** | Send a record with a missing value down **every** branch, with fractional weights proportional to the branch sizes |
| **Classifying** | Follow every branch and combine the leaves' class distributions using those weights |

CART takes a different route, **surrogate splits**: at each node it also stores backup tests on other attributes that mimic the main split, and uses the best available backup when the main attribute is missing.

---

## ID3, C4.5, and CART

| | ID3 | C4.5 | CART |
|---|---|---|---|
| **Split criterion** | Information gain | Gain ratio | Gini index (classification), squared error (regression) |
| **Split type** | Multiway | Multiway (categorical), binary (continuous) | Always binary |
| **Continuous attributes** | No | Yes (thresholds) | Yes (thresholds) |
| **Missing values** | No | Fractional records | Surrogate splits |
| **Pruning** | None | Pessimistic (error-based) | Cost-complexity with cross-validation |
| **Regression trees** | No | No | Yes |

Modern libraries (scikit-learn's `DecisionTreeClassifier`, for example) implement an optimized CART and let you choose `criterion="gini"` or `"entropy"`.

---

## Strengths and Limitations

| Strengths | Limitations |
|-----------|-------------|
| **Interpretable**: small trees can be read and checked by experts | **Greedy**: each split is locally best; the tree isn't globally optimal |
| **Fast** to build and very fast to apply (a few comparisons per record) | **Axis-parallel boundaries**: diagonal boundaries need many small steps |
| **No scaling or encoding needed**; handles mixed attribute types | **Overfitting** if not pruned |
| **Robust to irrelevant attributes**: they're simply not chosen | **Unstable**: a small change in the data can produce a very different tree |
| Handles missing values | **Data fragmentation**: deep nodes hold too few records to make reliable decisions |
| Built-in **feature selection**: the attributes near the root matter most | **Replication**: the same subtree may appear in several branches |

### The diagonal-boundary problem

```text
 True boundary: x₂ = x₁           A tree's approximation: a staircase
   x₂ │      + +  /                 x₂ │       + + ┌─
      │   + +   /  −                   │    + +  ┌─┘ −
      │ +     /  −  −                  │ +     ┌─┘ −  −
      │     /  −                       │     ┌─┘  −
      └───────────── x₁                └─────────── x₁
```

A linear model ([09-04](09-04-linear-discriminants-and-perceptron.md)) captures this boundary with one line; a tree needs many splits. When data looks like this, either use a different model or create a feature such as `x₂ − x₁` ([03-04](03-04-dimensionality-and-feature-selection.md)).

### Beyond single trees

Two widely used extensions combine many trees to fix the instability and greedy-split problems: **random forests** (many trees on bootstrap samples with random attribute subsets, which then vote) and **gradient-boosted trees** (trees added one at a time, each correcting the errors of the ones before). They're more accurate and much less interpretable.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Pre-pruning | Stop growing early (depth, min records, min gain) |
| Post-pruning | Grow fully, then replace subtrees with leaves when that doesn't hurt estimated error |
| Reduced-error pruning | Prune using a validation set |
| Surrogate split | A backup test used when the main attribute is missing |
| Data fragmentation | Deep nodes have too few records to decide reliably |
| ID3 / C4.5 / CART | Info gain, multiway / gain ratio, pruning, continuous / Gini, binary, cost-complexity |

## Common Mistakes

- Reporting the accuracy of an unpruned tree on its own training data (often near 100%).
- Pruning with the test set; use a validation set or cross-validation.
- Assuming the attributes a tree didn't use are irrelevant; a correlated attribute may have been chosen instead.
- Scaling or one-hot encoding data for a tree "just in case"; it doesn't help and one-hot encoding can hurt.
- Expecting a single tree to model diagonal or smooth boundaries efficiently.

---

> **Exercises:** [06 · Decision Trees exercises](../02-exercises/06-decision-trees-exe.md)
>
> **Quiz:** [Module 06 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=06)
>
> **Project:** [05 · Decision Tree from Scratch](../04-projects/05-decision-tree-from-scratch/README.md)

---

⬅️ Previous: [06-03: Gain, Gain Ratio & Gini Split](06-03-choosing-the-best-split.md)  
➡️ Next: [07-01: Bayes' Theorem for Classification](07-01-bayes-theorem.md)
