# 06-01: Hunt's Algorithm & Test Conditions

A decision tree classifies a record by asking a sequence of questions: *Is the contract monthly? If so, are visits low?* Each answer sends the record down a branch until it reaches a leaf that names the class. Trees are fast, need no scaling, handle mixed attribute types, and can be drawn on a whiteboard, which is why they remain among the most widely used classifiers. This lesson covers how a tree is structured, the greedy algorithm that grows one, and the kinds of questions (test conditions) a node can ask.

---

## Anatomy of a Tree

```text
                    ┌───────────────┐
                    │  Contract?    │   ← ROOT node: no incoming edge
                    └──────┬────────┘
               Monthly ┌───┴───┐ Annual
                       ▼       ▼
               ┌────────────┐ ┌──────┐
               │  Visits?   │ │  No  │  ← LEAF (terminal) node: holds a class label
               └─────┬──────┘ └──────┘
              Low ┌──┴──┐ High
                  ▼     ▼
              ┌─────┐ ┌──────┐
              │ Yes │ │  No  │
              └─────┘ └──────┘
   INTERNAL nodes (Contract?, Visits?) hold attribute tests; edges hold test outcomes.
```

**To classify a record**, start at the root, apply the test, follow the matching edge, and repeat until you reach a leaf. A Monthly member with High visits goes Contract? → Monthly → Visits? → High → **No**.

The same data can be fit by many different trees. Finding the *smallest* tree that classifies the training data correctly is computationally infeasible (NP-hard) for realistic data, so practical algorithms grow a good tree **greedily**.

---

## Hunt's Algorithm

Hunt's algorithm is the basis of ID3, C4.5, and CART. Let Dₜ be the set of training records that reach node t:

```text
GrowTree(Dₜ):
  if all records in Dₜ belong to the same class y:
      t becomes a LEAF labeled y
  else if Dₜ is empty:
      t becomes a LEAF labeled with the majority class of its parent
  else if no attribute can split Dₜ further (all records identical on attributes):
      t becomes a LEAF labeled with the majority class of Dₜ
  else:
      choose the best attribute test condition          ← how? see 06-02 and 06-03
      split Dₜ into child subsets, one per outcome
      call GrowTree on each child
```

It's **recursive** (each child is grown the same way), **top-down** (from the root to the leaves), and **greedy** (each split is chosen to look best right now, without looking ahead).

### Growing the churn tree step by step

Using the ten members from [05-02](05-02-rule-based-classifiers.md) (4 Yes, 6 No):

```text
Step 1: Root holds all 10 records (4 Yes, 6 No): mixed, so split.
        Best test (by information gain, next lessons): Contract.
          Monthly → 6 records (4 Yes, 2 No)   mixed: keep splitting
          Annual  → 4 records (0 Yes, 4 No)   pure:  leaf "No"

Step 2: Monthly node (4 Yes, 2 No). Best test: Visits.
          Low  → members 1, 2, 6   (3 Yes, 0 No)   pure: leaf "Yes"
          High → members 4, 8, 10  (1 Yes, 2 No)   mixed

Step 3: The Monthly–High node could split again on Age, but each child would hold
        a single record. A stopping rule (06-04) makes it a leaf: majority class "No".
```

---

## Test Conditions by Attribute Type

### Binary attributes

Two outcomes:

```text
     Owns car?
     /       \
   Yes        No
```

### Nominal attributes

| Split | Example | Notes |
|-------|---------|-------|
| **Multiway** | One branch per value: Young / Middle / Senior | Natural; ID3 and C4.5 do this |
| **Binary** | Group the values into two sets: {Young} vs. {Middle, Senior} | CART does this; a nominal attribute with k values has 2^(k−1) − 1 possible binary groupings |

### Ordinal attributes

Multiway, or binary groupings that **preserve the order**:

```text
 Valid:    {Small, Medium} | {Large, XL}         {Small} | {Medium, Large, XL}
 Invalid:  {Small, Large}  | {Medium, XL}        ← violates the order
```

### Continuous attributes

Two options:

| Option | How | Example |
|--------|-----|---------|
| **Binary decision** | Test `A ≤ v` (or `A < v`) for some threshold v | Tenure ≤ 13 months? |
| **Discretize first** | Turn the attribute into ordinal bins, then split as ordinal | Tenure ∈ {short, medium, long} |

Finding the best threshold v means trying candidates. The standard method (detailed in [06-03](06-03-choosing-the-best-split.md)):

```text
1. Sort the records by the attribute.
2. Candidate thresholds = midpoints between adjacent distinct values.
3. Evaluate the impurity of each candidate split; keep the best.
```

With n records there are at most n − 1 candidates. Sorting once and sweeping through them updates the class counts incrementally, so the search is fast.

---

## Every Split Is a Line in Attribute Space

A test on one attribute splits the space with a line (a hyperplane) **parallel to an axis**. A tree is a stack of such cuts, so its decision boundary is made of rectangles:

```text
 Visits/week                       Tree:
     │      No          │                 Tenure ≤ 13?
   4 │  ─ ─ ─ ─ ─ ─ ─ ─ ┤ No                /       \
     │      ●  Yes      │                Visits ≤ 2?  No
   2 ├──────────────────┤               /     \
     │  ● ●  Yes        │             Yes      No
     └──────────────────┴──── Tenure
                        13
```

When the true boundary is diagonal, a tree needs many small steps to approximate it. [06-04](06-04-trees-in-practice.md) returns to that limitation.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Root / internal / leaf node | First test / later tests / class label |
| Hunt's algorithm | Recursive, top-down, greedy splitting until nodes are pure or can't be split |
| Multiway split | One branch per attribute value |
| Binary split | Two branches: value groups or a threshold |
| Ordinal grouping | Binary groups must keep the order |
| Continuous split | `A ≤ v`, with v chosen from midpoints of sorted values |

## Common Mistakes

- Grouping ordinal values in a way that breaks their order.
- Thinking the greedy algorithm finds the best possible tree; it finds a good one.
- Forgetting the empty-node case: a branch can receive no training records, and it still needs a label.
- Trying every value as a threshold instead of midpoints between adjacent sorted values.

---

> **Exercises:** [06 · Decision Trees exercises](../02-exercises/06-decision-trees-exe.md)
>
> **Quiz:** [Module 06 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=06)
>
> **Project:** [05 · Decision Tree from Scratch](../04-projects/05-decision-tree-from-scratch/README.md)

---

⬅️ Previous: [05-03: Learning Rules: Sequential Covering & RIPPER](05-03-learning-rules.md)  
➡️ Next: [06-02: Impurity: Entropy, Gini & Error](06-02-impurity-measures.md)
