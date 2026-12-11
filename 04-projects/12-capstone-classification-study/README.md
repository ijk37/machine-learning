# 🏁 Project 12: Capstone Classification Study

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_12-Capstone-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 12">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Capstone (Python, standard library only, plus a written report) · **Modules:** all, especially 05–10 · **Difficulty:** ⭐⭐⭐⭐⭐ · **Time:** 2–3 weeks

---

## 🎯 Objective

Run a complete, fair classification study, from raw file to recommendation. Seven models from the course (ZeroR, 1R, a decision tree, Naive Bayes, k-NN, logistic regression and a small neural network) are compared on the same folds with the same metrics. You then choose a decision threshold for the job the model will do, tune a hyperparameter without peeking at the test folds, read what the models learned, and write it up. Finally, you repeat the study on a public dataset of your choice.

The provided data come from an invented diabetes-screening program: a model flags people for a follow-up test. That makes the costs concrete. A missed case goes untreated, and a false alarm costs a healthy person a clinic visit.

## 📚 Background

| Idea | Where it comes from |
|------|---------------------|
| ZeroR and 1R baselines | the scores any real model must beat ([05-01](../../01-notes/05-01-classification-task.md), [05-03](../../01-notes/05-03-learning-rules.md)) |
| Decision trees, Naive Bayes, k-NN | [06-01](../../01-notes/06-01-hunts-algorithm-and-splits.md) to [06-04](../../01-notes/06-04-trees-in-practice.md), [07-02](../../01-notes/07-02-naive-bayes.md), [07-03](../../01-notes/07-03-k-nearest-neighbors.md) |
| Logistic regression, neural networks | [09-05](../../01-notes/09-05-logistic-regression.md), [10-02](../../01-notes/10-02-multilayer-networks-and-backprop.md), [10-03](../../01-notes/10-03-training-neural-networks.md) |
| Precision, recall, F1, ROC and AUC, cost-sensitive thresholds | [08-01](../../01-notes/08-01-confusion-matrix-and-metrics.md), [08-02](../../01-notes/08-02-roc-and-cost-sensitive.md) |
| Stratified, repeated 10-fold CV; nested CV for tuning | [08-03](../../01-notes/08-03-holdout-and-cross-validation.md), [08-04](../../01-notes/08-04-overfitting-and-model-selection.md) |
| Imputation, standardization, one-hot coding inside each training fold | [02-03](../../01-notes/02-03-data-quality.md), [03-02](../../01-notes/03-02-discretization-and-encoding.md), [03-03](../../01-notes/03-03-normalization-and-transformation.md) |
| Who is affected when a model is wrong | [01-03](../../01-notes/01-03-process-and-ethics.md) |

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates `screening.csv` (seed 37) |
| `screening.csv` | 500 invented patients: age, BMI, waist, fasting glucose, blood pressure (5% missing), family history, activity, smoking, and the class `diabetes` (28.6% yes) |
| `study.py` | the whole study: data checks, seven models, repeated stratified CV, paired comparison, threshold analysis, nested CV, explanations; works on any CSV |
| [`report-template.md`](report-template.md) | the structure for your written report |

## 🧩 Tasks

### Part A: Run and read the study

1. Run `python study.py selftest`, then `python study.py describe`. Which column was dropped, and what would go wrong if a model could use it? Which two numeric attributes carry nearly the same information? Which attribute looks unrelated to the class?
2. Run `python study.py compare`. ZeroR scores 0.714 accuracy without looking at a single attribute. Which model barely beats it on accuracy? Why is AUC a fairer way to rank these models than accuracy?
3. Logistic regression and the neural network tie on accuracy (0.789). Which is better by AUC, and on how many of the 30 folds? [10-03](../../01-notes/10-03-training-neural-networks.md) claims that on small tabular data, simpler models often match or beat a neural network. Does this study agree?
4. At threshold 0.5, no model catches more than 62% of the diabetes cases. Why is that a problem for a screening program, and why isn't it a fault of the models?
5. The paired comparison counts fold-by-fold wins. The 30 folds aren't independent: any two training sets share most of their records. Why does that make "24 of 30" weaker evidence than 24 wins in 30 independent trials?

### Part B: Decisions

1. Run `python study.py threshold`. At the recommended threshold of 0.10, out of 100 people screened, how many are sent for follow-up and what share of cases is caught? Where does the theoretical threshold 1 / (1 + 10) come from ([08-02](../../01-notes/08-02-roc-and-cost-sensitive.md)), and why does the observed best land so close to it?
2. Change `miss_cost` in `section_threshold` to 5 and then 20. How does the cost-minimizing threshold move? Who should decide the cost ratio: the analyst, the clinic, or the patients?
3. Run `python study.py tune`. The compared k-NN used k = 15, fixed in advance; nested CV picks 31 or 61 in every outer fold. Explain why the nested estimate (0.819) is the honest one, and why the optimism of reporting the best fixed k grows with the number of candidates you try.
4. Run `python study.py explain`. Which attributes do both the logistic model and the tree rely on? The data were generated with BMI, not waist, as a risk factor, yet waist gets the larger weight. Why? The tree's last split uses blood pressure, which has no direct effect in the generating model. What might it be standing in for, and how many patients is that split based on?

### Part C: Your own study

1. Choose a public dataset with a two-class target from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/) or [OpenML](https://www.openml.org/), for example Breast Cancer Wisconsin (Diagnostic), Heart Disease, or a few thousand rows of Bank Marketing. Save it as a CSV file and run the same study:

    ```bash
    python study.py demo --data your_data.csv --target your_class_column
    ```

    Add `--positive VALUE` if the positive class isn't the rarer one. Columns are detected as numeric or nominal automatically; check the `describe` output to make sure they were read the way you expect.

2. Add at least one improvement of your own to `study.py` (for example, one of the extensions below) and measure its effect with the same protocol.
3. Write your report with [report-template.md](report-template.md).

## ▶️ Expected output (`python study.py demo`)

```text
== The data ==
screening.csv: 500 records, 5 numeric and 3 nominal attributes; diabetes = yes for 143 (28.6%)
   dropped as an identifier (a different value in almost every record): patient
   numeric          missing      min   median      max    mean, yes  mean, other
   age                    0       25       48       75         55.6         46.0
   bmi                    0       17     28.6     43.7         30.3         27.7
   waist_cm               0       55       90      128         94.4         87.9
   glucose                0       47       95      148        108.0         90.7
   blood_pressure        23       76      122      174        125.6        119.4
   nominal           each value: how many records, and the share with diabetes = yes
   family_history    no 349 (22%), yes 151 (43%)
   activity          moderate 204 (25%), low 183 (42%), high 113 (13%)
   smoker            no 398 (29%), yes 102 (27%)
   most correlated numeric pair: bmi and waist_cm (r = 0.93)

== Seven models, one protocol ==
seven models, stratified 10-fold cross-validation run 3 times: 30 folds, the same for every model
mean ± standard deviation over the folds; accuracy, precision, recall and F1 use threshold 0.5
   model                              accuracy      precision         recall             F1            AUC
   ZeroR                         0.714 ± 0.009  0.000 ± 0.000  0.000 ± 0.000  0.000 ± 0.000  0.500 ± 0.000
   1R                            0.763 ± 0.051  0.654 ± 0.153  0.389 ± 0.112  0.480 ± 0.120  0.776 ± 0.079
   Decision tree                 0.739 ± 0.049  0.605 ± 0.165  0.433 ± 0.155  0.474 ± 0.108  0.764 ± 0.071
   Naive Bayes                   0.769 ± 0.062  0.604 ± 0.120  0.611 ± 0.144  0.599 ± 0.111  0.819 ± 0.071
   k-NN (k = 15)                 0.781 ± 0.047  0.699 ± 0.144  0.431 ± 0.139  0.520 ± 0.129  0.804 ± 0.076
   Logistic regression           0.789 ± 0.062  0.679 ± 0.146  0.518 ± 0.147  0.579 ± 0.128  0.837 ± 0.073
   Neural network (8 hidden)     0.789 ± 0.061  0.674 ± 0.139  0.539 ± 0.157  0.587 ± 0.128  0.814 ± 0.073

paired comparison with the best mean AUC, Logistic regression, fold by fold:
   model                         AUC difference   folds better / tied / worse
   ZeroR                         -0.337 ± 0.073              0 /    0 /    30
   1R                            -0.061 ± 0.063              6 /    0 /    24
   Decision tree                 -0.073 ± 0.035              1 /    0 /    29
   Naive Bayes                   -0.018 ± 0.026              6 /    1 /    23
   k-NN (k = 15)                 -0.033 ± 0.032              4 /    0 /    26
   Neural network (8 hidden)     -0.023 ± 0.032              6 /    0 /    24
   a model that loses on nearly every fold is worse; small differences with wins on both sides
   are noise from this sample, and then the simpler, more explainable model is the better choice

== A threshold for screening ==
choosing a screening threshold for Logistic regression from its out-of-fold predictions
(first repetition: every record scored by a model that never saw it); a missed case is taken to cost
10 times as much as a false alarm, which sends a healthy person for a follow-up test
   threshold   flagged   recall   precision   missed   false alarms     cost
        0.50     22.6%    53.8%       68.1%       66             36      696
        0.40     28.8%    62.9%       62.5%       53             54      584
        0.30     38.2%    73.4%       55.0%       38             86      466
        0.25     44.6%    80.4%       51.6%       28            108      388
        0.20     49.6%    85.3%       49.2%       21            126      336
        0.15     57.4%    88.8%       44.3%       16            160      320
        0.10     66.6%    95.8%       41.1%        6            196      256
        0.05     78.0%    97.9%       35.9%        3            250      280
   lowest cost at threshold 0.10; for well-calibrated probabilities, theory puts it at 1 / (1 + 10) = 0.09
   (choosing the threshold on these same predictions flatters it a little: confirm it on new data)

== Tuning without peeking ==
nested cross-validation for k-NN: an inner 5-fold CV inside each outer training set picks k
from 1, 5, 15, 31, 61 by AUC; the outer 10 folds measure the whole procedure
   outer fold   k chosen   outer AUC
            1         61       0.941
            2         31       0.748
            3         61       0.819
            4         31       0.862
            5         31       0.876
            6         31       0.751
            7         61       0.746
            8         31       0.809
            9         61       0.850
           10         61       0.790
   nested estimate (k chosen inside each training set): mean AUC 0.819
   every k scored on the same outer folds: k = 1 0.645, k = 5 0.760, k = 15 0.795, k = 31 0.821, k = 61 0.816
   choosing k = 31 because it scored best on those folds, and reporting 0.821,
   would let the test folds help pick the model: an optimism of +0.002 here, and more with more candidates

== What the models learned ==
logistic regression fitted to all 500 records (ridge 1, numeric inputs standardized), strongest effects first:
   attribute                   weight  odds ratio   for
   glucose                      +1.09        2.97   one standard deviation (17.0)
   activity = high              -0.95        0.39   against activity = moderate
   family_history = yes         +0.89        2.45   against family_history = no
   activity = low               +0.74        2.09   against activity = moderate
   age                          +0.59        1.81   one standard deviation (14.9)
   waist_cm                     +0.24        1.27   one standard deviation (13.8)
   smoker = yes                 -0.16        0.85   against smoker = no
   bmi                          +0.10        1.10   one standard deviation (5.4)
   blood_pressure               -0.03        0.97   one standard deviation (14.8)

the decision tree fitted to all 500 records (depth ≤ 4, at least 10 per leaf); p = P(diabetes = yes) in each leaf
   glucose ≤ 92.5
   │  age ≤ 51.5
   │  │  family_history = no
   │  │  │  age ≤ 26.5: p = 0.17  (1 of 10)
   │  │  │  age > 26.5: p = 0.01  (0 of 106)
   │  │  family_history = yes
   │  │  │  glucose ≤ 86.5: p = 0.07  (1 of 28)
   │  │  │  glucose > 86.5: p = 0.42  (4 of 10)
   │  age > 51.5
   │  │  waist_cm ≤ 72.5: p = 0.06  (0 of 14)
   │  │  waist_cm > 72.5
   │  │  │  activity = low: p = 0.35  (7 of 21)
   │  │  │  activity ≠ low: p = 0.19  (5 of 30)
   glucose > 92.5
   │  glucose ≤ 122.5
   │  │  activity = high
   │  │  │  glucose ≤ 109: p = 0.06  (1 of 34)
   │  │  │  glucose > 109: p = 0.35  (6 of 18)
   │  │  activity ≠ high
   │  │  │  age ≤ 49.5: p = 0.30  (26 of 87)
   │  │  │  age > 49.5: p = 0.60  (64 of 107)
   │  glucose > 122.5
   │  │  blood_pressure ≤ 130
   │  │  │  bmi ≤ 31.95: p = 0.50  (5 of 10)
   │  │  │  bmi > 31.95: p = 0.75  (8 of 10)
   │  │  blood_pressure > 130: p = 0.94  (15 of 15)
```

The demo takes about 40 seconds. `--repeats 10`, the full recommendation of [08-03](../../01-notes/08-03-holdout-and-cross-validation.md), takes about two minutes.

## ✅ Checkpoints

- [ ] `selftest` passes (stratified folds, metrics, AUC, IRLS, and imputation fitted on the training records only)
- [ ] `describe` drops `patient` and finds `bmi` and `waist_cm` correlated at r = 0.93
- [ ] Logistic regression has the best mean AUC (0.837) and beats the neural network (0.814) on 24 of 30 folds
- [ ] The cost-minimizing threshold is 0.10: it catches 95.8% of cases and flags 66.6% of people
- [ ] Nested CV estimates the tuned k-NN at AUC 0.819
- [ ] Your own study runs end to end on a public dataset, and your report follows the template

## 📦 Deliverables

1. Your answers to Parts A and B.
2. Your modified `study.py`, and your dataset (or a link to it, with its licence).
3. Your report (four to six pages), following [report-template.md](report-template.md).

## 🚀 Extensions

- Replace the fold counting with the **corrected resampled t-test** (Nadeau and Bengio), which allows for the overlap between training sets.
- Tune the tree's depth and the neural network's hidden-layer size with **nested CV**, the way `tune` does for k.
- Add a **calibration** table for each model (mean predicted probability against the actual rate, in bins). Which models' probabilities can be trusted in the cost analysis?
- Compare moving the threshold afterwards with **cost-sensitive training** (weighting the positive records by the cost ratio).
- Report performance **by group** (activity level, or age bands) to check whether the model works equally well for everyone.

---

<div align="center" markdown>

[← 11 · Neural Network from Scratch](../11-neural-network-from-scratch/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Resources →](../../05-resources/README.md)

</div>
