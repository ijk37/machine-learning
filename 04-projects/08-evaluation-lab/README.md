# 📊 Project 08: Evaluation Lab

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_08-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 08">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Module:** 08 Evaluation & Overfitting · **Difficulty:** ⭐⭐⭐ · **Time:** 3–4 hours

---

## 🎯 Objective

Two screening models score the same 1,000 cases. Which is better? Work it out properly: confusion matrices at a threshold, ROC curves and AUC over all thresholds, the cheapest threshold once misses and false alarms have prices, and then two traps that catch even experienced analysts: a single holdout split that flatters you, and a "discovery" that is really the best of fifty coin flips.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Confusion matrix | TP, FP, FN, TN at one threshold; every metric is a ratio of these |
| Precision / recall | of the flagged cases, how many are positive / of the positives, how many are flagged |
| ROC curve | TPR against FPR as the threshold falls from 1 to 0 |
| AUC | area under the ROC curve = chance a random positive outscores a random negative |
| Cost threshold | for calibrated probabilities, flag when `P(+) > C(FP) / (C(FP) + C(FN))` |
| Holdout versus CV | one split gives one noisy estimate; k-fold CV averages k of them |
| Multiple comparisons | test enough candidates and some will look significant by luck |

Read first: [08-01 Confusion Matrix & Metrics](../../01-notes/08-01-confusion-matrix-and-metrics.md), [08-02 ROC & Cost-Sensitive Learning](../../01-notes/08-02-roc-and-cost-sensitive.md), [08-03 Holdout & Cross-Validation](../../01-notes/08-03-holdout-and-cross-validation.md), and [08-04 Overfitting & Model Selection](../../01-notes/08-04-overfitting-and-model-selection.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates both datasets (seed 37) |
| `scores.csv` | 1,000 invented screening cases (12.9% positive) with scores from model A and model B |
| `patients.csv` | 240 invented patients (glucose, BMI, diagnosis) for the holdout experiment |
| `evaluate.py` | every metric and experiment; `selftest` checks it against the Module 08 exercises |
| `output/roc.svg` | written by `roc`: both ROC curves as a vector image (ignored by Git) |

Model A's scores are calibrated probabilities. Model B is very sure about half of the positives and confused about the rest. Keep that in mind when the numbers disagree.

## 🧩 Tasks

### Part A: One threshold

1. Run `python evaluate.py selftest`. It reproduces the confusion-matrix and ROC exercises from the [Module 08 exercises](../../02-exercises/08-evaluation-exe.md).
2. Run `python evaluate.py metrics`. Both models beat the 87.1% "always negative" baseline by only a point or two. Why is accuracy such a poor guide here?
3. At threshold 0.5, model A has better precision and model B has far better recall. Is B the better model, or is 0.5 just a bad threshold for A? Try `--threshold 0.2`.

### Part B: All thresholds

1. Run `python evaluate.py roc` and open `output/roc.svg` in a browser. The AUCs differ by 0.005, yet the curves look nothing alike. Where does each model win?
2. A hospital can afford to follow up only 1 in 100 healthy patients (FPR = 1%). Which model should it use, and how many more positives does it catch?
3. A different program must catch at least 90% of positives. Which model now, and at what false positive rate?
4. Explain in one sentence why the area under the curve and the share of correctly ranked pairs are the same number.

### Part C: Costs, variance, and luck

1. Run `python evaluate.py cost`. At 0.5, B is twice as cheap as A; at each model's best threshold, A is cheaper. What changed? Why does the formula's threshold (0.048) work for A but not for B?
2. Rerun with `--fn-cost 5`. How do the best thresholds move, and why?
3. Run `python evaluate.py variance`. A single holdout split could have reported anything from 75% to 96%. If you had published one split, how wrong could you have been, and how does 10-fold CV fix it?
4. Run `python evaluate.py dredge`. A noise feature scores 65% on 60 records. Explain the 0.75 on the second-to-last line, and what an honest analyst should have done before believing the 65%.

## ▶️ Expected output (`python evaluate.py demo`)

```text
== Metrics at threshold 0.5 ==
1000 test cases, 129 positive (12.9%); predict positive when score ≥ 0.5
   always predicting negative would score 87.1% accuracy

model A:            predicted +   predicted −
   actual +                25           104
   actual −                13           858
   accuracy 0.883   error 0.117   precision 0.658   recall 0.194   specificity 0.985   FPR 0.015   F1 0.299

model B:            predicted +   predicted −
   actual +                82            47
   actual −                59           812
   accuracy 0.894   error 0.106   precision 0.582   recall 0.636   specificity 0.932   FPR 0.068   F1 0.607

== ROC and AUC ==
model A: AUC 0.852 (area under the curve) = 0.852 (share of positive–negative pairs ranked correctly)
model B: AUC 0.847 (area under the curve) = 0.847 (share of positive–negative pairs ranked correctly)
   true positive rate at a fixed false positive rate:
   FPR         1%      5%     10%     20%     40%
   model A  14.7%   34.1%   51.9%   72.9%   92.2%
   model B  58.1%   63.6%   67.4%   76.0%   82.9%

ROC curves (A, B; * where they meet; · is the diagonal):
   1.0 │                      AAAAAAAAAAAAAAAA***
       │                 AAAAA       BBBBBBBBB·
       │               AA     BBBBBBB       ·
       │             AA BBBBBB            ·
       │           **BBB                ·
   0.8 │       B***                   ·
       │     BB                     ·
       │  BBBAAA                  ·
       │ B                      ·
       │                      ·
   0.5 │B   A               ·
       │   A              ·
       │                ·
       │  A           ·
       │            ·
   0.2 │ A        ·
       │        ·
       │      ·
       │    ·
       │A ·
   0.0 │·
       └─────────────────────────────────────────
        0                                 FPR 1.0
   wrote output\roc.svg

== Costs and thresholds ==
a missed positive costs 20, a false alarm costs 1
   for calibrated probabilities the cheapest threshold is C(FP) / (C(FP) + C(FN)) = 0.048
   model A: cost at 0.5 = 2,093 (13 FP, 104 FN);  at 0.048 = 554;  best = 516 at threshold 0.065 (396 FP, 6 FN)
   model B: cost at 0.5 = 999 (59 FP, 47 FN);  at 0.048 = 879;  best = 729 at threshold 0.315 (249 FP, 24 FN)
   the formula works for model A (its scores are calibrated probabilities) but not for B

== Holdout versus cross-validation ==
240 patients, nearest-centroid classifier on glucose and BMI
   method                               runs   mean    sd     min    max
   holdout (2/3 train, 1/3 test)         200  83.5%   3.6%  75.0%  96.2%
   10-fold cross-validation               20  83.8%   0.3%  82.9%  84.2%
   leave-one-out (deterministic)           1  83.8%
   16 of 200 holdout splits overstate accuracy by 5 points or more

== Multiple comparisons ==
50 features of pure noise (coin flips) and a label that is also a coin flip, n = 60
   best feature on this data: noise_26, accuracy 65.0%
   the same rule on 20,000 fresh records: 49.3%
   chance that one noise feature reaches 39/60 or better (either polarity): 0.027
   chance that at least one of 50 does: 0.75
   a Bonferroni-style correction would demand p < 0.0010 for each feature
```

## ✅ Checkpoints

- [ ] `selftest` passes (accuracy 0.94, precision 0.6, recall 0.75, F1 0.667; AUC 0.80; TP 4, FP 2, FN 1, TN 3)
- [ ] AUC is 0.852 for A and 0.847 for B, by both methods
- [ ] At FPR = 1%, B catches 58.1% of positives and A only 14.7%
- [ ] With misses costing 20, A's cheapest threshold (0.065) is close to the formula's 0.048; B's (0.315) is not
- [ ] Holdout estimates have a standard deviation of 3.6%; 10-fold CV estimates, 0.3%

## 📦 Deliverables

1. A one-page recommendation: which model for the 1%-FPR program, which for the 90%-recall program, and which threshold for each, with the numbers that justify them.
2. Your answers to Part C.

## 🚀 Extensions

- Add a **precision–recall curve** and its area. With only 12.9% positives, does it separate the models differently from ROC?
- **Calibrate** model B: bin its scores into deciles and replace each score with the share of positives in its bin. Does the cost formula work for the calibrated B?
- Add a **paired comparison**: for each of 20 CV repetitions on `patients.csv`, compare nearest-centroid with a second classifier (for example, 5-NN from Project 07) and report the mean difference and its spread.
- Repeat the dredging experiment with n = 600 records. What happens to the best noise feature's accuracy, and why?

---

<div align="center" markdown>

[← 07 · k-NN & Choosing k](../07-knn-and-choosing-k/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 09 · Linear Regression Lab →](../09-linear-regression-lab/README.md)

</div>
