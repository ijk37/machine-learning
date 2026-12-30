# 05-03: Learning Rules: Sequential Covering & RIPPER

Writing rules by hand works for ten records, not ten thousand. This lesson covers how algorithms **learn** rules: the simple but surprisingly strong **1R** baseline, the **sequential covering** strategy behind most rule learners, the **FOIL information gain** used to grow rules, the **RIPPER** algorithm, and the **indirect** method of reading rules off a decision tree.

---

## Direct vs. Indirect Methods

| | Direct methods | Indirect methods |
|---|---|---|
| **How** | Extract rules straight from the data | Build another model (usually a decision tree), then convert it to rules |
| **Examples** | 1R, RIPPER, CN2, sequential covering | C4.5rules: one rule per root-to-leaf path |

---

## 1R: One Rule

1R builds rules that test **a single attribute**:

```text
For each attribute A:
    For each value v of A:
        predict the majority class among records with A = v
    count the total training errors of these rules
Choose the attribute whose rules make the fewest errors
```

On the gym data from [05-02](05-02-rule-based-classifiers.md):

| Attribute | Rules (value → majority class) | Errors |
|-----------|-------------------------------|--------|
| **Contract** | Monthly → Yes (4 of 6), Annual → No (4 of 4) | **2** |
| Visits | Low → Yes (3 of 5), High → No (4 of 5) | 3 |
| Age | Young → tie (2–2), Middle → No (2 of 3), Senior → No (2 of 3) | 4 |

1R picks **Contract** with 8 of 10 correct (80% training accuracy). It's a crude model, but on many real datasets 1R comes within a few percentage points of far more complex learners, which makes it an excellent sanity check. If your sophisticated model can't beat 1R, something is wrong.

---

## Sequential Covering

Most direct rule learners use **sequential covering**: learn one good rule, remove the records it covers, and repeat.

```text
R = { }                                  # the rule list, initially empty
for each class c (in some order):
    while the stopping condition isn't met:
        r = Learn-One-Rule(data, c)       # grow one high-accuracy rule for class c
        remove the training records covered by r
        append r to R
append a default rule {} → remaining class
```

```text
 Before          After rule 1           After rule 2
 + + − −         [+ +]  − −              ·   ·  − −
 + − + −    ──►  [+]   −  + −    ──►     ·  −  [+] −     covered records are removed,
 − + − −          −  +  − −               −  [+] − −     so later rules focus on
                                                         what's still unexplained
```

Removing covered records matters: without it, the next rule might rediscover the same pattern.

### Learn-One-Rule: general-to-specific

Start with the most general rule, `{} → c` (covers everything), and greedily **add one condition at a time**, each time picking the condition that improves the rule most. Stop when the rule is accurate enough or no condition helps.

```text
{} → Yes
   ├─ + (Contract = Monthly) → Yes        ← best first step
   │     ├─ + (Visits = Low) → Yes        ← best second step: now 100% accurate
   │     └─ + (Age = Young) → Yes
   ├─ + (Visits = Low) → Yes
   └─ + (Age = Young) → Yes
```

---

## FOIL's Information Gain

How do you score "improves the rule most"? Accuracy alone favors tiny rules (one record, 100% accurate). **FOIL's information gain** balances accuracy and coverage:

```text
Rule R0: A → c          covers p₀ positive and n₀ negative records
Rule R1: A ∧ B → c      covers p₁ positive and n₁ negative records

Gain(R0 → R1) = p₁ × [ log₂( p₁ / (p₁ + n₁) ) − log₂( p₀ / (p₀ + n₀) ) ]
```

- The bracket rewards an increase in accuracy (in bits).
- The factor **p₁** rewards rules that still cover many positives.

### Worked example: growing the first churn rule

Target class Yes. The empty rule covers all 10 records: p₀ = 4, n₀ = 6.

```text
Candidate first condition        p₁  n₁   Gain = p₁ [log₂(p₁/(p₁+n₁)) − log₂(4/10)]
Contract = Monthly                4   2    4 × [log₂(4/6) − log₂(0.4)] = 4 × 0.737 ≈ 2.95  ← best
Visits = Low                      3   2    3 × [log₂(3/5) − log₂(0.4)] = 3 × 0.585 ≈ 1.75
Age = Young                       2   2    2 × [log₂(2/4) − log₂(0.4)] = 2 × 0.322 ≈ 0.64
```

Now R0 = (Contract = Monthly) → Yes, with p₀ = 4, n₀ = 2:

```text
Add Visits = Low     p₁ = 3, n₁ = 0    3 × [log₂(1) − log₂(4/6)] = 3 × 0.585 ≈ 1.75   ← best
Add Age = Young      p₁ = 2, n₁ = 0    2 × [log₂(1) − log₂(4/6)] = 2 × 0.585 ≈ 1.17
```

Both candidates give a perfectly accurate rule, but `Visits = Low` covers more positives, so it wins. The learned rule is `(Contract = Monthly) ∧ (Visits = Low) → Yes`.

---

## RIPPER

**RIPPER** (Repeated Incremental Pruning to Produce Error Reduction) is the best-known direct rule learner, and scales well to large, noisy datasets.

| Step | What RIPPER does |
|------|------------------|
| **Class order** | Learns rules for the **smallest class first**, treating the other classes as negative. For two classes, the majority class becomes the **default**. For more classes, it repeats from smallest to largest. |
| **Growing** | Starts from `{} → c` and adds the condition with the highest **FOIL gain**, until the rule covers no negative examples. |
| **Pruning** | Immediately prunes each new rule on a separate **validation set**: removes trailing conditions while the metric `v = (p − n) / (p + n)` improves (p and n counted on validation data). |
| **Stopping** | Stops adding rules when a new rule would make the rule set's description length (a measure of complexity plus errors) grow too much, or when its error rate on validation data exceeds 50%. |
| **Optimizing** | After building the set, revisits each rule and tries replacement and revised versions, keeping whichever makes the whole set better. |

On the churn data, RIPPER learns rules for **Yes** (4 records) and lets **No** (6 records) be the default.

> [!NOTE]
> Pruning on held-out data is what keeps RIPPER from writing a rule for every noisy record. It's the same overfitting defense trees use ([06-04](06-04-trees-in-practice.md), [08-04](08-04-overfitting-and-model-selection.md)).

---

## Indirect Method: Rules from a Decision Tree

Every path from the root of a decision tree to a leaf is a rule:

```text
              Contract?
            /           \
       Monthly          Annual
         │                 │
      Visits?             No        Rules:
      /     \                       (Contract = Annual) → No
    Low     High                    (Contract = Monthly) ∧ (Visits = Low) → Yes
     │        │                     (Contract = Monthly) ∧ (Visits = High) → No
    Yes      No
```

Rules read off a tree are automatically **mutually exclusive and exhaustive**. They can then be simplified: drop conditions that don't hurt accuracy, merge rules, and order them by class (the C4.5rules approach).

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| 1R | Best set of single-attribute rules; a strong baseline |
| Sequential covering | Learn a rule, remove the records it covers, repeat |
| Learn-One-Rule | Grow a rule from `{}` by adding the best condition each step |
| FOIL gain | `p₁ [log₂(p₁/(p₁+n₁)) − log₂(p₀/(p₀+n₀))]` |
| RIPPER | Smallest class first; FOIL gain to grow; validation pruning with `(p − n)/(p + n)` |
| Indirect method | One rule per root-to-leaf path of a tree |

## Common Mistakes

- Choosing conditions by accuracy alone, which produces tiny, overfit rules.
- Forgetting to remove covered records between rules.
- In the FOIL formula, multiplying by p₀ instead of **p₁** (the positives covered by the *new* rule).
- Assuming RIPPER learns rules for every class; for two classes it learns the minority class and defaults to the majority.

---

> **Exercises:** [05 · Rule-Based Classification exercises](../02-exercises/05-rule-based-exe.md)
>
> **Quiz:** [Module 05 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=05)
>
> **Project:** [04 · Rule Learner](../04-projects/04-rule-learner/README.md)

---

⬅️ Previous: [05-02: Rule-Based Classifiers](05-02-rule-based-classifiers.md)  
➡️ Next: [06-01: Hunt's Algorithm & Test Conditions](06-01-hunts-algorithm-and-splits.md)
