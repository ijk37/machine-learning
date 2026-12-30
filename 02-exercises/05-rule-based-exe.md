# 05 · Exercises: Rule-Based Classification

> **Notes reference:** [05-01](../01-notes/05-01-classification-task.md) · [05-02](../01-notes/05-02-rule-based-classifiers.md) · [05-03](../01-notes/05-03-learning-rules.md)
>
> **Quiz:** [Module 05 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=05)

---

## The Loan Data

Questions 2–9 use this dataset of 12 past loan applicants. The class attribute is **Default** (did the applicant fail to repay?). Exercise set 06 uses the same records, plus an Income column.

| # | Employment | Credit | Owns home | Default |
|---|-----------|--------|-----------|---------|
| 1 | Salaried | Poor | No | Yes |
| 2 | Salaried | Good | Yes | No |
| 3 | Self | Fair | No | No |
| 4 | Salaried | Fair | Yes | Yes |
| 5 | Self | Poor | No | No |
| 6 | Salaried | Poor | No | Yes |
| 7 | Self | Good | No | No |
| 8 | Self | Poor | Yes | Yes |
| 9 | Salaried | Poor | Yes | Yes |
| 10 | Salaried | Fair | No | No |
| 11 | Self | Good | Yes | No |
| 12 | Salaried | Good | No | No |

Five applicants defaulted (Yes) and seven did not (No).

---

## Q1: Is it classification?

For each task, decide whether it is classification. If it is, name the class attribute and say whether it is binary or multiclass.

1. Predicting whether a loan applicant will default.
2. Predicting how many dollars a customer will spend next month.
3. Grouping customers into segments when no segment labels exist.
4. Assigning a credit grade (Good, Fair, or Poor) to a new applicant.
5. Explaining which attributes separate past defaulters from non-defaulters, with no plan to score new applicants.

**Solution**

| # | Classification? | Notes |
|---|-----------------|-------|
| 1 | Yes, binary | Class attribute: Default (Yes/No) |
| 2 | No | The target is numeric: that's **regression** |
| 3 | No | No class labels to learn from: that's **clustering** (unsupervised) |
| 4 | Yes, multiclass | Three classes; they happen to be ordered |
| 5 | Yes, descriptive | A classifier used to **explain** the data rather than to predict new records |

---

## Q2: Coverage and accuracy

Compute the coverage and accuracy of each rule on the loan data.

```text
R1: (Credit = Poor)                              → Default = Yes
R2: (Credit = Good)                              → Default = No
R3: (Employment = Self) ∧ (Owns home = No)       → Default = No
```

**Solution**

```text
R1 covers #1, 5, 6, 8, 9     coverage = 5/12 ≈ 41.7%    accuracy = 4/5 = 80%    (#5 is a No)
R2 covers #2, 7, 11, 12      coverage = 4/12 ≈ 33.3%    accuracy = 4/4 = 100%
R3 covers #3, 5, 7           coverage = 3/12 = 25%      accuracy = 3/3 = 100%
```

Accuracy is measured only over the records a rule covers. R1 is the least accurate rule but covers the most records.

---

## Q3: Mutually exclusive? Exhaustive?

Treat {R1, R2, R3} from Q2 as one rule set.

1. Is it mutually exclusive? Find every record that triggers more than one rule.
2. Is it exhaustive? Find every record that triggers no rule.

**Solution**

1. **No.** Two records trigger two rules each:
    - \#5 (Self, Poor, No) triggers R1 (→ Yes) **and** R3 (→ No): a **conflict**.
    - \#7 (Self, Good, No) triggers R2 and R3, which both say No: an overlap, but a harmless one.
2. **No.** #4 and #10 (both Salaried with Fair credit) trigger no rule.

The fixes are the ones from the notes: order the rules into a decision list to settle the conflicts, and add a default rule to catch the uncovered records.

---

## Q4: Order matters

Turn the rule set into a decision list ending with the default rule `{} → No` (No is the majority class). Compute the training accuracy for each order:

- (a) R1, R2, R3, default
- (b) R3, R1, R2, default

**Solution**

```text
(a) #5: R1 fires first → Yes ✗ (actual No)
    #4: no rule fires  → default No ✗ (actual Yes)
    every other record is correct                    → 10/12 ≈ 83.3%

(b) #5: R3 fires first → No ✓
    #4: no rule fires  → default No ✗
    every other record is correct                    → 11/12 ≈ 91.7%
```

The order only matters where rules overlap. Here that's #5, where putting the 100%-accurate R3 ahead of the 80%-accurate R1 fixes the conflict. #4 stays wrong in both lists: no rule describes a salaried applicant with Fair credit who defaulted.

---

## Q5: The 1R baseline

Build the 1R classifier for the loan data. For each attribute, give the rule set and its number of training errors. Which attribute does 1R choose?

**Solution**

| Attribute | Value → majority class (Yes, No counts) | Errors |
|-----------|------------------------------------------|--------|
| Employment | Salaried → Yes (4, 3) · Self → No (1, 4) | 3 + 1 = **4** |
| Credit | Good → No (0, 4) · Fair → No (1, 2) · Poor → Yes (4, 1) | 0 + 1 + 1 = **2** |
| Owns home | Yes → Yes (3, 2) · No → No (2, 5) | 2 + 2 = **4** |

1R chooses **Credit**: Good → No, Fair → No, Poor → Yes. It misclassifies #4 and #5, so its training accuracy is 10/12 ≈ 83.3%: the same two mistakes as decision list (a) in Q4, from a single attribute. That's why 1R makes a useful baseline: a more complex model must beat it to justify the extra complexity.

---

## Q6: FOIL gain, first condition

A rule learner is growing a rule for **Default = Yes**, starting from `{} → Yes`, which covers all 12 records (p₀ = 5, n₀ = 7). Compute the FOIL gain of every candidate condition and pick the best.

**Solution**

```text
Baseline:  log₂(p₀/(p₀+n₀)) = log₂(5/12) ≈ −1.263

Condition               p₁  n₁   log₂(p₁/(p₁+n₁))   FOIL gain = p₁ × (log₂(…) + 1.263)
Credit = Poor            4   1        −0.322          4 × 0.941   ≈  3.76   ← best
Employment = Salaried    4   3        −0.807          4 × 0.456   ≈  1.82
Owns home = Yes          3   2        −0.737          3 × 0.526   ≈  1.58
Credit = Fair            1   2        −1.585          1 × (−0.322) ≈ −0.32
Employment = Self        1   4        −2.322          1 × (−1.059) ≈ −1.06
Owns home = No           2   5        −1.807          2 × (−0.544) ≈ −1.09
Credit = Good            0   4           —            covers no positives: rejected
```

**Credit = Poor** wins. It covers as many positives as Employment = Salaried (4) but with far fewer negatives, and FOIL gain rewards both accuracy and coverage.

---

## Q7: FOIL gain, second condition

The rule `(Credit = Poor) → Yes` still covers one negative record.

1. Which record is it?
2. Compute the FOIL gain of each condition that could be added next (the rule now covers p₀ = 4, n₀ = 1).
3. What does sequential covering do once the rule is finished?

**Solution**

1. **#5** (Self, Poor, No), the only non-defaulter with Poor credit.
2. FOIL gain of each candidate:

    ```text
    Baseline:  log₂(4/5) ≈ −0.322

    Condition               Covers       p₁  n₁   FOIL gain
    Employment = Salaried   #1, 6, 9      3   0    3 × (0 + 0.322)      ≈  0.97   ← best
    Owns home = Yes         #8, 9         2   0    2 × (0 + 0.322)      ≈  0.64
    Owns home = No          #1, 5, 6      2   1    2 × (−0.585 + 0.322) ≈ −0.53
    Employment = Self       #5, 8         1   1    1 × (−1 + 0.322)     ≈ −0.68
    ```

    Two conditions remove #5 completely, and FOIL gain prefers the one that keeps **more positives**. The finished rule is `(Credit = Poor) ∧ (Employment = Salaried) → Yes`, which is 100% accurate on #1, 6, 9. Growth stops because the rule covers no negatives.

3. Sequential covering **removes** #1, 6, 9 from the training set and grows the next rule for Yes from what is left. The remaining positives are #4 and #8.

---

## Q8: RIPPER

1. In which order does RIPPER learn the classes of the loan data, and what becomes the default class?
2. A rule grown on a larger training set is `(Credit = Poor) ∧ (Employment = Salaried) ∧ (Owns home = No) → Yes`. RIPPER prunes by deleting a final sequence of conditions, scoring each version on a separate pruning set:

| Rule version | p (positives covered) | n (negatives covered) |
|--------------|----------------------|----------------------|
| All three conditions | 2 | 1 |
| Last condition deleted | 4 | 1 |
| Last two conditions deleted | 5 | 3 |

Using v = (p − n) / (p + n), which version does RIPPER keep?

**Solution**

1. Classes are learned from **smallest to largest**. Yes (5 records) comes first, and the majority class No (7 records) becomes the **default**: no rules are learned for it.
2. Score each version:

    ```text
    All three conditions:        v = (2 − 1) / (2 + 1) = 0.33
    Last condition deleted:      v = (4 − 1) / (4 + 1) = 0.60   ← highest
    Last two conditions deleted: v = (5 − 3) / (5 + 3) = 0.25
    ```

    RIPPER keeps `(Credit = Poor) ∧ (Employment = Salaried) → Yes`. The third condition helped on the growing set but hurt on unseen data, a sign that it was fitting noise.

---

## Q9: Rules from a tree (the indirect method)

This decision tree classifies every loan record correctly. (You'll grow it yourself in exercise set 06.)

```text
                    Credit?
          ┌────────────┼─────────────┐
        Good          Fair          Poor
         No        Owns home?     Employment?
                   ┌────┴────┐    ┌─────┴──────┐
                  Yes        No  Salaried     Self
                  Yes        No    Yes      Owns home?
                                            ┌───┴───┐
                                           Yes      No
                                           Yes      No
```

1. Write one rule per leaf, and list the training records each rule covers.
2. Is the rule set mutually exclusive? Exhaustive?
3. Which rules rest on a single training record, and why is that a concern?

**Solution**

1. One rule per root-to-leaf path:

```text
r1: (Credit = Good)                                              → No    #2, 7, 11, 12
r2: (Credit = Fair) ∧ (Owns home = Yes)                          → Yes   #4
r3: (Credit = Fair) ∧ (Owns home = No)                           → No    #3, 10
r4: (Credit = Poor) ∧ (Employment = Salaried)                    → Yes   #1, 6, 9
r5: (Credit = Poor) ∧ (Employment = Self) ∧ (Owns home = Yes)    → Yes   #8
r6: (Credit = Poor) ∧ (Employment = Self) ∧ (Owns home = No)     → No    #5
```

2. **Both.** Every record follows exactly one root-to-leaf path, so rules read off a tree are always mutually exclusive and exhaustive. (Simplifying the rules afterward can break both properties.)
3. **r2, r5, and r6** each cover one record. A rule supported by a single example is as likely to describe noise as a real pattern, so these are the first candidates for pruning (set 06, Q7).

---

⬅️ Previous: [04 · Exercises: Similarity & Distance](04-similarity-exe.md)  
➡️ Next: [06 · Exercises: Decision Trees](06-decision-trees-exe.md)
