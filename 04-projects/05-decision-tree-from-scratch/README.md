# 🌳 Project 05: Decision Tree from Scratch

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_05-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 05">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Module:** 06 Decision Trees · **Difficulty:** ⭐⭐⭐ · **Time:** 4–5 hours

---

## 🎯 Objective

Build a decision tree learner from scratch: entropy, Gini and gain ratio, multiway splits for categories, threshold splits for numbers, pre-pruning, and two kinds of post-pruning. Then use it to **watch overfitting happen**: as the tree grows, training accuracy climbs to 100% while test accuracy falls, and pruning wins most of it back.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Hunt's algorithm | split recursively, top-down and greedily, until nodes are pure or can't be split |
| Information gain | `Entropy(parent) − Σ (nⱼ/n) Entropy(childⱼ)` |
| Gain ratio | gain ÷ split information; penalizes splits into many small branches |
| Gini | `1 − Σ pᵢ²`; CART's criterion |
| Numeric split | `A ≤ v`, with v tried at the midpoints between sorted values |
| Pre-pruning | stop early: maximum depth, minimum records, minimum gain |
| Pessimistic pruning | prune when `leaf errors + Ω ≤ subtree errors + Ω × leaves` |
| Reduced-error pruning | prune when a validation set's errors don't go up |

Read first: [06-01 Hunt's Algorithm & Splits](../../01-notes/06-01-hunts-algorithm-and-splits.md), [06-02 Impurity Measures](../../01-notes/06-02-impurity-measures.md), [06-03 Choosing the Best Split](../../01-notes/06-03-choosing-the-best-split.md), and [06-04 Trees in Practice](../../01-notes/06-04-trees-in-practice.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates `sessions.csv` from three hidden purchase rules plus noise (seed 37) |
| `sessions.csv` | 900 invented shop sessions: device, visitor type, traffic source, weekend, pages, minutes, discount |
| `tree.py` | the learner, both pruning methods, and the experiments; `selftest` checks it against the Module 06 exercises |

The script splits the data the same way every time: 600 training sessions (the first 200 of which double as a validation set for reduced-error pruning) and 300 test sessions.

## 🧩 Tasks

### Part A: Growing

1. Run `python tree.py selftest`. It reproduces the root entropy, the credit split's gain and gain ratio, the ID trap, and the best income threshold from the [Module 06 exercises](../../02-exercises/06-decision-trees-exe.md).
2. Run `python tree.py grow --max-depth 3`. Several splits produce children that **all** predict "no" (for example, `device` under `traffic_source = direct`). Why did the learner make a split that doesn't change any prediction?
3. Run `python tree.py grow` (no depth limit). How many leaves does it have? Find three leaves that hold a single session and explain why they exist.

### Part B: Overfitting and criteria

1. Run `python tree.py depth`. Sketch the training and test curves. At which depth does the test curve peak, and what happens to the gap between the curves after that?
2. Run `python tree.py criteria`. The three criteria pick nearly the same root, yet their full trees differ in test accuracy by several points. Why do the criteria matter **less** once depth is limited?
3. Run `python tree.py idtrap`. Explain the numbers: why is `session_id`'s information gain so large, and why does its split information (9.23) give it away?

### Part C: Pruning and write-up

1. Run `python tree.py prune`. Explain why Ω = 0.5 barely prunes, Ω = 1 prunes to 16 leaves, and Ω = 2 leaves almost nothing.
2. The best Ω here was found by looking at **test** accuracy. Why is that cheating, and how should Ω be chosen? (See [08-04](../../01-notes/08-04-overfitting-and-model-selection.md).)
3. Reduced-error pruning grows its tree on only 400 sessions. Is that a fair comparison with pessimistic pruning on all 600? What does it cost?
4. Open `make_data.py` and compare the hidden rules with the Ω = 1 tree. Which rules did the tree recover, and where does it approximate a rule with a different attribute?

## ▶️ Expected output (`python tree.py demo`)

```text
tree grown on 600 sessions (entropy, max depth 3, min split 2): 16 leaves, depth 3
   training accuracy 84.3%   test accuracy 87.3%
   [pages_viewed]  (no 460, yes 140)
      ≤ 8.5: [traffic_source]  (no 414, yes 72)
         = direct: [device]  (no 87, yes 4)
            = desktop: → no  (no 33, yes 4)
            = mobile: → no  (no 41)
            = tablet: → no  (no 13)
         = email: [minutes_on_site]  (no 50, yes 26)
            ≤ 1.9: → no  (no 19, yes 1)
            > 1.9: → no  (no 31, yes 25)
         = search: [minutes_on_site]  (no 157, yes 30)
            ≤ 1.8: → no  (no 33)
            > 1.8: → no  (no 124, yes 30)
         = social: [minutes_on_site]  (no 120, yes 12)
            ≤ 2.4: → no  (no 27)
            > 2.4: → no  (no 93, yes 12)
      > 8.5: [visitor]  (no 46, yes 68)
         = new: [traffic_source]  (no 32, yes 10)
            = direct: → no  (no 5)
            = email: → yes  (no 5, yes 7)
            = search: → no  (no 16, yes 1)
            = social: → no  (no 6, yes 2)
         = returning: [device]  (no 14, yes 58)
            = desktop: → yes  (no 11, yes 12)
            = mobile: → yes  (no 2, yes 39)
            = tablet: → yes  (no 1, yes 7)

maximum depth versus accuracy (entropy, trained on 600, tested on 300):
   depth  leaves   train    test   (#: test accuracy, from 70% to 95%)
       1       2   80.3%   82.3%   #########################
       2       6   84.0%   88.7%   #####################################
       3      16   84.3%   87.3%   ###################################
       4      28   87.0%   89.7%   #######################################
       5      44   89.0%   87.3%   ###################################
       6      62   91.3%   84.0%   ############################
       7      73   93.2%   83.0%   ##########################
       8      81   93.7%   83.0%   ##########################
       9      91   95.0%   83.0%   ##########################
      10      96   95.3%   82.7%   #########################
    full     137  100.0%   80.7%   #####################
   best test accuracy at depth 4; past it, training accuracy keeps rising while test accuracy falls

splitting criterion (full trees, then trees limited to depth 4):
   criterion          root split                 leaves   test   | depth 4: leaves   test
   information gain   pages_viewed ≤ 8.5            137   80.7%   |           28   89.7%
   gain ratio         pages_viewed ≤ 9.5            145   75.3%   |           19   86.7%
   Gini               pages_viewed ≤ 8.5            139   78.7%   |           30   89.3%

post-pruning (full entropy tree on 600 sessions):
   tree                                         leaves    test
   full tree                                       137   80.7%
   pessimistic pruning (Ω = 0.5, all 600 rows)      92   82.0%
   pessimistic pruning (Ω = 1, all 600 rows)        16   90.0%
   pessimistic pruning (Ω = 2, all 600 rows)         3   88.7%
   full tree on the 400 growing rows               101   77.7%
   reduced-error pruning (200 validation rows)      22   87.0%

the tree after pessimistic pruning with Ω = 1:
   [pages_viewed]  (no 460, yes 140)
      ≤ 8.5: [traffic_source]  (no 414, yes 72)
         = direct: → no  (no 87, yes 4)
         = email: [minutes_on_site]  (no 50, yes 26)
            ≤ 1.9: → no  (no 19, yes 1)
            > 1.9: [discount_pct]  (no 31, yes 25)
               ≤ 12.5: → no  (no 23, yes 9)
               > 12.5: → yes  (no 8, yes 16)
         = search: → no  (no 157, yes 30)
         = social: → no  (no 120, yes 12)
      > 8.5: [visitor]  (no 46, yes 68)
         = new: [traffic_source]  (no 32, yes 10)
            = direct: → no  (no 5)
            = email: [weekend]  (no 5, yes 7)
               = no: [minutes_on_site]  (no 5, yes 3)
                  ≤ 12.2: → yes  (no 1, yes 3)
                  > 12.2: → no  (no 4)
               = yes: → yes  (yes 4)
            = search: → no  (no 16, yes 1)
            = social: → no  (no 6, yes 2)
         = returning: [device]  (no 14, yes 58)
            = desktop: [pages_viewed]  (no 11, yes 12)
               ≤ 12.5: → yes  (no 6, yes 12)
               > 12.5: → no  (no 5)
            = mobile: → yes  (no 2, yes 39)
            = tablet: → yes  (no 1, yes 7)

root split with session_id included as an attribute (600 unique values):
   information gain: session_id 0.784 (split info 9.23); pages_viewed ≤ 8.5 0.109 (split info 0.70); minutes_on_site ≤ 1.9 0.059 (split info 0.65)
   gain ratio: pages_viewed ≤ 9.5 0.160 (split info 0.57); minutes_on_site ≤ 13.55 0.115 (split info 0.32); session_id 0.085 (split info 9.23)
   information gain picks session_id: one pure leaf per training session, useless on new data
```

The demo takes a few seconds: every numeric attribute tries every midpoint at every node.

## ✅ Checkpoints

- [ ] `selftest` passes (entropy 0.980, gain 0.4495, gain ratio 0.289, ID gain ratio 0.273, threshold 49)
- [ ] The full tree reaches 100% training accuracy but only 80.7% test accuracy
- [ ] Test accuracy peaks at depth 4 (89.7%)
- [ ] Pessimistic pruning with Ω = 1 gives 16 leaves and 90.0% test accuracy
- [ ] You can explain why information gain chooses `session_id` and gain ratio doesn't

## 📦 Deliverables

1. Your training-versus-test sketch from Part B, with the depth you'd choose and why.
2. Your answers to Parts A–C, and the Ω = 1 tree rewritten as plain-language rules.

## 🚀 Extensions

- Add **binary splits for categorical attributes** (CART style): try every way of dividing the values into two groups. How much slower is it, and does the tree get smaller?
- Choose Ω (or the maximum depth) with **5-fold cross-validation** on the 600 training sessions, then evaluate once on the test set.
- Handle **missing values**: blank out 10% of `traffic_source` values and send records down every branch weighted by branch size, as C4.5 does.
- Convert the pruned tree into a rule set (the indirect method from Project 04) and compare it with the rules learned there.

---

<div align="center" markdown>

[← 04 · Rule Learner](../04-rule-learner/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 06 · Naive Bayes Spam Filter →](../06-naive-bayes-spam-filter/README.md)

</div>
