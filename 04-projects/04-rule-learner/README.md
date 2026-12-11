# 📋 Project 04: Rule Learner

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_04-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 04">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Module:** 05 Rule-Based Classification · **Difficulty:** ⭐⭐⭐ · **Time:** 3–4 hours

---

## 🎯 Objective

Implement 1R and a RIPPER-style sequential-covering learner (FOIL gain to grow each rule, validation pruning to shorten it), run them on support tickets, and compare the rules they find with the **hidden rules** that generated the data. You'll see a strong baseline collapse on imbalanced classes, an unpruned learner memorize noise, and pruning recover something close to the truth.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| ZeroR | always predict the majority class: the baseline every model must beat |
| 1R | for each attribute, one rule per value predicting that value's majority class; keep the best attribute |
| Sequential covering | learn a rule, remove the records it covers, repeat |
| Learn-One-Rule | start from `{ }` and add the condition with the best FOIL gain |
| FOIL gain | `p₁ [log₂(p₁/(p₁+n₁)) − log₂(p₀/(p₀+n₀))]` |
| RIPPER pruning | grow on 2/3 of the data, then delete final conditions while `v = (p − n)/(p + n)` on the other 1/3 doesn't drop |
| Decision list | ordered rules, first match wins, default rule last |

Read first: [05-02 Rule-Based Classifiers](../../01-notes/05-02-rule-based-classifiers.md) and [05-03 Learning Rules](../../01-notes/05-03-learning-rules.md). The [Module 05 exercises](../../02-exercises/05-rule-based-exe.md) do the same calculations by hand.

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates `tickets.csv` from three hidden escalation rules plus noise (seed 37) |
| `tickets.csv` | 600 invented support tickets; 18% were escalated |
| `rules.py` | ZeroR, 1R, FOIL gain, Learn-One-Rule, RIPPER-style pruning, and decision-list evaluation |

## 🧩 Tasks

### Part A: Baselines

1. Run `python rules.py selftest`. It reproduces the 1R error counts and a FOIL gain from the Module 05 exercises.
2. Run `python rules.py oner`. Every attribute ties at 74 errors. Explain why 1R collapses to ZeroR here, using the class proportions.
3. ZeroR scores 83% test accuracy. Why is that number useless for the people who handle escalations? Which metric in the demo's final table tells the real story?

### Part B: Growing and pruning rules

1. Run `python rules.py covering --no-prune`. How many rules does it learn, and how many training records do the last ten cover? What are those rules learning?
2. Run `python rules.py covering`. Open `make_data.py` and compare the pruned rules with the three hidden rules. Which hidden rules were recovered exactly? Which learned rule carries a **spurious** condition that pruning failed to remove?
3. Rule 1 (`tier = enterprise ∧ reopened = yes ∧ product = web`) and rule 4 (`tier = enterprise ∧ reopened = yes`) overlap. Why did the learner produce the narrow version first? (Hint: FOIL gain rewards rules that cover many positives **and** no negatives.)
4. Change the seed in `sequential_covering` (for example, `seed=7`) and rerun. Which rules are stable, and which depend on the random grow/prune split?

### Part C: Decision lists and write-up

1. The demo reports how many training records fire more than one rule. Reverse the order of the pruned rules (`rules[::-1]` before evaluating) and rerun. Does test accuracy change? Why or why not, given that every rule predicts the same class?
2. Write a one-page memo to a support manager: the five rules in plain language, how often each is right, and what the default rule means for tickets that match none of them.

## ▶️ Expected output (`python rules.py demo`)

```text
tickets.csv: 600 records, attributes channel, priority, product, tier, first_response, reopened
training 400 (74 escalated = yes), test 200

ZeroR: always predict escalated = no

1R: one rule per value of each attribute; predict the value's majority class
   channel         errors  74/400   chat→no, email→no, phone→no
   priority        errors  74/400   high→no, low→no, medium→no
   product         errors  74/400   app→no, hardware→no, web→no
   tier            errors  74/400   enterprise→no, free→no, pro→no
   first_response  errors  74/400   fast→no, slow→no
   reopened        errors  74/400   no→no, yes→no
   best attribute: channel (74 errors)
   every value of every attribute still has a 'no' majority, so 1R collapses to ZeroR

sequential covering without pruning (rules for the minority class first):
   learned 25 rules with 4.3 conditions on average; 12 of them cover 2 or fewer training records
   rule 1: (tier = enterprise ∧ reopened = yes ∧ product = web) → escalated = yes
   rule 2: (priority = high ∧ first_response = slow ∧ tier = pro) → escalated = yes
   rule 3: (product = hardware ∧ channel = phone ∧ tier = free ∧ first_response = slow) → escalated = yes
   ... and 22 more, ending with
   rule 25: (first_response = fast ∧ tier = free ∧ reopened = no ∧ priority = low ∧ channel = chat ∧ product = web) → escalated = yes

sequential covering with RIPPER-style pruning (grow on 2/3, prune on 1/3):
   rule 1: (tier = enterprise ∧ reopened = yes ∧ product = web) → escalated = yes   covers 12 remaining, 12 positive
   rule 2: (priority = high ∧ first_response = slow ∧ channel = email) → escalated = yes   covers 14 remaining, 12 positive   (pruned from 4 conditions: dropped product = app)
   rule 3: (channel = phone ∧ product = hardware) → escalated = yes   covers 20 remaining, 16 positive   (pruned from 4 conditions: dropped tier = free, reopened = yes)
   rule 4: (tier = enterprise ∧ reopened = yes) → escalated = yes   covers 16 remaining, 10 positive   (pruned from 3 conditions: dropped product = hardware)
   rule 5: (priority = high ∧ first_response = slow) → escalated = yes   covers 8 remaining, 5 positive   (pruned from 3 conditions: dropped channel = phone)
   stop: the next rule would be wrong more often than right

the pruned decision list on the training data:
   rule                                                                          coverage  accuracy
   (tier = enterprise ∧ reopened = yes ∧ product = web) → escalated = yes            3.0%    100.0%
   (priority = high ∧ first_response = slow ∧ channel = email) → escalated = yes     3.8%     86.7%
   (channel = phone ∧ product = hardware) → escalated = yes                          5.0%     80.0%
   (tier = enterprise ∧ reopened = yes) → escalated = yes                            7.5%     76.7%
   (priority = high ∧ first_response = slow) → escalated = yes                       6.8%     77.8%
   ({ }) → escalated = no                                                          100.0%     81.5%
   32 training records fire more than one rule (order decides); 330 fire none (the default rule decides)

test set (200 records), positive class escalated = yes:
   model                        rules  accuracy  precision   recall
   ZeroR                            1     83.0%       0.0%     0.0%   TP  0 FP  0 FN 34 TN 166
   1R on channel                    3     83.0%       0.0%     0.0%   TP  0 FP  0 FN 34 TN 166
   covering, no pruning            26     91.5%      75.8%    73.5%   TP 25 FP  8 FN  9 TN 158
   covering, pruned                 6     94.5%      82.9%    85.3%   TP 29 FP  6 FN  5 TN 160
```

## ✅ Checkpoints

- [ ] `selftest` passes (1R errors 4, 2, 4; FOIL gain 3.764)
- [ ] You can explain why 1R predicts "no" for every attribute value
- [ ] The pruned list has 5 rules plus the default, and scores 94.5% accuracy with 85.3% recall on the test set
- [ ] You can match each pruned rule to a hidden rule in `make_data.py`, and name the spurious condition

## 📦 Deliverables

1. Your answers to Parts A and B, with the rule lists you compared.
2. The one-page memo from Part C.

## 🚀 Extensions

- Add **Laplace accuracy** `(p + 1)/(p + n + 2)` as an alternative rule-quality measure for growing rules, and compare the rule lists it produces with FOIL gain's.
- Learn rules for **both** classes and use them as an **unordered** rule set with voting. How do you resolve conflicts, and how does accuracy compare?
- Implement the **indirect method**: build a decision tree on the same data (see Project 05) and turn each root-to-leaf path into a rule. Which rule set is smaller?

---

<div align="center" markdown>

[← 03 · Similarity Search](../03-similarity-search/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 05 · Decision Tree from Scratch →](../05-decision-tree-from-scratch/README.md)

</div>
