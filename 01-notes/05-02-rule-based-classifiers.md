# 05-02: Rule-Based Classifiers

A rule-based classifier is a list of IF–THEN statements: *IF the contract is monthly AND visits are low, THEN the member will churn*. It's one of the most readable models there is. A manager, a doctor, or an auditor can check every rule. This lesson covers how rules are written, the two numbers that describe a rule's quality (coverage and accuracy), and what happens when rules overlap or leave gaps.

---

## Anatomy of a Rule

```text
r:   (Contract = Monthly) ∧ (Visits = Low)   →   Churn = Yes
     └──────────── antecedent ────────────┘      └ consequent ┘
          (LHS: conjunction of conditions)          (RHS: class)
```

- The **antecedent** (left-hand side, condition) is a **conjunction** (AND) of attribute tests, each of the form `(attribute op value)` with op one of `=, ≠, <, ≤, >, ≥`.
- The **consequent** (right-hand side) is a class label.
- A rule **covers** a record if the record satisfies every condition in the antecedent. The rule is then said to **fire** (or be triggered) for that record.

---

## Running Example: Gym Membership Churn

All examples in this module use these ten members. Four churned (Yes) and six stayed (No).

| # | Contract | Visits | Age | Churn |
|---|----------|--------|-----|-------|
| 1 | Monthly | Low | Young | Yes |
| 2 | Monthly | Low | Middle | Yes |
| 3 | Annual | Low | Young | No |
| 4 | Monthly | High | Senior | No |
| 5 | Annual | High | Middle | No |
| 6 | Monthly | Low | Senior | Yes |
| 7 | Annual | Low | Senior | No |
| 8 | Monthly | High | Young | Yes |
| 9 | Annual | High | Young | No |
| 10 | Monthly | High | Middle | No |

---

## Coverage and Accuracy

For a rule `r: A → y` on a dataset D:

```text
Coverage(r) = |A|      / |D|       fraction of ALL records that satisfy the antecedent
Accuracy(r) = |A ∩ y|  / |A|       fraction of COVERED records whose class is y
```

where |A| is the number of records covered and |A ∩ y| the number of those that also have class y.

### Worked examples

```text
R1: (Contract = Monthly) → Yes
    covers members 1, 2, 4, 6, 8, 10                    |A| = 6
    of those, Yes:  1, 2, 6, 8                          |A ∩ y| = 4
    Coverage = 6/10 = 60%        Accuracy = 4/6 ≈ 66.7%

R2: (Contract = Monthly) ∧ (Visits = Low) → Yes
    covers members 1, 2, 6                              |A| = 3
    all three churned                                   |A ∩ y| = 3
    Coverage = 3/10 = 30%        Accuracy = 3/3 = 100%

R3: (Visits = High) → No
    covers members 4, 5, 8, 9, 10                       |A| = 5
    of those, No: 4, 5, 9, 10                           |A ∩ y| = 4
    Coverage = 5/10 = 50%        Accuracy = 4/5 = 80%
```

Adding a condition (R1 → R2) made the rule **more accurate but less general**. That trade-off drives every rule-learning algorithm ([05-03](05-03-learning-rules.md)).

> [!TIP]
> Keep the two denominators straight. **Coverage** divides by **all** records; **accuracy** divides by the records the rule **covers**.

---

## Using a Rule Set to Classify

To classify a record, find the rules that cover it. Two properties of the rule set decide whether that's straightforward:

| Property | Definition | Guarantees |
|----------|------------|------------|
| **Mutually exclusive** | No two rules cover the same record | Every record triggers **at most one** rule |
| **Exhaustive** | Every possible record is covered by some rule | Every record triggers **at least one** rule |

If a rule set has both properties, every record triggers **exactly one** rule, and classification is trivial.

### When rules overlap (not mutually exclusive)

Take the set `{R1, R3}`. Members 4, 8, and 10 are all Monthly **and** High, so both rules fire: R1 says Yes, R3 says No. Which answer wins? Two standard fixes:

1. **Ordered rules (a decision list):** rank the rules by priority; the **first** rule that fires wins. Ranking can be by rule quality (accuracy, coverage) or by class.
2. **Unordered rules with voting:** let every firing rule vote, optionally weighted by its accuracy; the class with the most votes wins.

```text
Ordered rule list (decision list)              Classify member 8 (Monthly, High, Young):
1. (Contract = Monthly) ∧ (Visits = Low) → Yes      rule 1: no (Visits is High)
2. (Visits = High) → No                             rule 2: YES → predict No
3. (Contract = Annual) → No                         (rule 3 is never consulted)
4. default → No
```

Ordered lists are easy to apply but harder to read: rule 3 only means something *given* that rules 1 and 2 didn't fire.

### When rules leave gaps (not exhaustive)

Add a **default rule** with an empty antecedent, `{} → y_d`, at the end. It covers whatever nothing else covers. The default class is usually the **majority class** among the uncovered training records (or the majority class overall).

---

## Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Highly **expressive** and easy to **interpret** | Building an optimal rule set is computationally hard, so algorithms are greedy |
| Fast to apply to new records | Ordered lists are hard to read out of context |
| Handles redundant and irrelevant attributes well (they just don't appear in rules) | **Missing values in test records** are awkward: a rule can't be checked if its attribute is missing |
| Well suited to **imbalanced classes**: rules can target the rare class | Axis-parallel conditions, like trees |
| Performance comparable to decision trees | Can overfit if rules grow too specific |

Rule-based classifiers are popular wherever decisions must be justified: credit, insurance, medical triage, and regulatory settings.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Rule | `(conditions) → class` |
| Covers / fires | The record satisfies every condition |
| Coverage | Covered records ÷ all records |
| Accuracy | Correctly classified covered records ÷ covered records |
| Mutually exclusive | Each record triggers at most one rule |
| Exhaustive | Each record triggers at least one rule |
| Decision list | Ordered rules; first match wins |
| Default rule | `{} → majority class`, placed last |

## Common Mistakes

- Dividing accuracy by all records instead of covered records (or coverage by covered records).
- Forgetting the default rule, so some records get no prediction.
- Reading a rule in the middle of an ordered list as if it stood alone.
- Preferring a rule with 100% accuracy that covers a single record over a slightly less accurate rule that covers many; tiny rules usually reflect noise.

---

> **Exercises:** [05 · Rule-Based Classification exercises](../02-exercises/05-rule-based-exe.md)
>
> **Quiz:** [Module 05 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=05)
>
> **Project:** [04 · Rule Learner](../04-projects/04-rule-learner/README.md)

---

⬅️ Previous: [05-01: The Classification Task](05-01-classification-task.md)  
➡️ Next: [05-03: Learning Rules: Sequential Covering & RIPPER](05-03-learning-rules.md)
