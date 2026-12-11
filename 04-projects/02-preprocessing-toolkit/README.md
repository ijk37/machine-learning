# 🧰 Project 02: Preprocessing Toolkit

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_02-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 02">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Module:** 03 Preprocessing · **Difficulty:** ⭐⭐ · **Time:** 3–4 hours

---

## 🎯 Objective

Implement the preprocessing toolkit from Module 03 yourself (binning, scaling, transformation, encoding, sampling, and PCA), apply it to a gym-membership table, and see each technique's failure mode with real numbers: the outlier that ruins equal-width bins, the skew a log removes, the sample that misses a rare group, the PCA that only sees the attribute with the biggest units.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Equal width / equal frequency | bins of the same width, or with the same number of values |
| Entropy (supervised) binning | cut where class impurity drops most; the MDL rule decides when a cut is worth it |
| Min-max / z-score | `(v − min) / (max − min)` / `(v − μ) / σ` |
| Log transform | `log(1 + v)` pulls in a long right tail |
| Leakage rule | fit every scaler and cut point on training data only, then apply it to test data |
| One-hot / ordinal | k values → k binary columns / ordered values → ranks 0, 1, 2 |
| Stratified sampling | sample each group separately, so every group keeps its share |
| PCA | new perpendicular axes ordered by variance; standardize first |

Read first: [03-01 Aggregation & Sampling](../../01-notes/03-01-aggregation-and-sampling.md), [03-02 Discretization & Encoding](../../01-notes/03-02-discretization-and-encoding.md), [03-03 Normalization & Transformation](../../01-notes/03-03-normalization-and-transformation.md), and [03-04 Dimensionality & Feature Selection](../../01-notes/03-04-dimensionality-and-feature-selection.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates `members.csv`: 400 invented gym members (seed 37) |
| `members.csv` | age, income, tenure, distance, visits, plan, region, and whether the member churned |
| `preprocess.py` | the toolkit; each section runs on its own (`bins`, `scale`, `encode`, `sample`, `pca`, `prepare`) |
| `output/members_train.csv`, `output/members_test.csv` | written by `prepare` (ignored by Git) |

## 🧩 Tasks

### Part A: Binning and scaling

1. Run `python preprocess.py selftest`. It checks the PCA code against the worked example in [03-04](../../01-notes/03-04-dimensionality-and-feature-selection.md) and the entropy cuts against the 10-value example in [03-02](../../01-notes/03-02-discretization-and-encoding.md).
2. Run `python preprocess.py bins`. Why are the equal-width bins useless for income? Which binning would you hand to a rule learner, and why?
3. The entropy binning finds one cut for visits and rejects a second one at 5.5. Count the churners on each side of 5.5 among members with 3 or more visits (a few lines of Python or a spreadsheet will do). Is MDL being too cautious, or is the evidence really thin?
4. Run `python preprocess.py scale`. Explain in two sentences why the min-max median sits at 0.047, and what the log transform changes.

### Part B: Leakage, encoding, and sampling

1. In the `scale` output, three test incomes fall outside [0, 1]. Why is that correct, and what would go wrong if you "fixed" it by fitting the scaler on all 400 rows?
2. Run `python preprocess.py encode`. Plan is encoded as 0, 1, 2. Is the equal-gap assumption reasonable here? Use the churn rates by plan in your answer.
3. Run `python preprocess.py sample`. Simple random samples of 40 miss the true churn rate by more than 10 points about one time in eight. Stratified samples never do. What does stratifying **not** fix? (Look at the rare-group line.)

### Part C: PCA and write-up

1. Run `python preprocess.py pca`. How many components do you need to keep 90% of the variance? What does that tell you about how redundant the five attributes are?
2. Name PC1 from its loadings. Why is it hard to name PC4 or PC5?
3. Explain the last line: why does unstandardized PCA put 100% of the variance on income?
4. Run `python preprocess.py prepare` and open the two output files. List every parameter that was learned from the training rows.

## ▶️ Expected output (`python preprocess.py demo`)

```text
== Binning ==

income, equal width (k = 4): the two extreme incomes stretch the range
   bin 1  (    min, 184,500]  n=397  churn 26.7%  ########################################
   bin 2  (184,500, 353,000]  n=  1  churn  0.0%
   bin 3  (353,000, 521,500]  n=  1  churn  0.0%
   bin 4  (521,500,     max]  n=  1  churn  0.0%

income, equal frequency (k = 4): about 100 members per bin
   bin 1  (    min,  37,100]  n=101  churn 33.7%  ##########
   bin 2  ( 37,100,  47,650]  n= 99  churn 23.2%  ##########
   bin 3  ( 47,650,  63,700]  n=100  churn 31.0%  ##########
   bin 4  ( 63,700,     max]  n=100  churn 18.0%  ##########

visits_per_month, supervised entropy binning with the MDL stopping rule
   cut points found: 2.5
   bin 1  (    min,     2.5]  n=103  churn 60.2%  ##########
   bin 2  (    2.5,     max]  n=297  churn 14.8%  ##############################
   next best cut 1.5 inside the bin of 103: gain 0.0033 bits, below the MDL threshold 0.1107, so rejected
   next best cut 5.5 inside the bin of 297: gain 0.0330 bits, below the MDL threshold 0.0403, so rejected
   (for comparison, age gets 0 cut points: it says little about churn)

== Scaling and transformation ==

income min-max to [0, 1]: median member at 0.047; middle half within [0.031, 0.071]
   95% of members sit below 0.116: two extreme incomes use up most of the range
income z-score: mean -0.00, sd 1.00, range [-0.89, 14.71]
age z-score: range [-1.90, 3.04]  (now comparable with income)

skewness of income: 9.55   after log(1 + x): 0.56
log-income z-score range: [-2.38, 5.77]  (the extremes are now about 5.8 sd out, not 14.7)

the leakage rule: fit the scaler on the 300 training rows only
   income training range [16,300, 410,000]; test range [16,000, 690,000]
   scaled test values span [-0.001, 1.711]; 3 fall outside [0, 1], and that is correct
   fitting on all 400 rows instead would set max = 690,000 from a test record: the test set leaks into training

== Encoding ==

region one-hot: 1 column → 5 columns: region_Central, region_East, region_North, region_South, region_West
   M0001  East     → [0, 1, 0, 0, 0]
   M0002  West     → [0, 0, 0, 0, 1]
   M0003  East     → [0, 1, 0, 0, 0]
   M0004  Central  → [1, 0, 0, 0, 0]
   distance between East and West: 1.414 (√2), the same for every pair of regions
   with integer codes 1–5 instead, distances range from 1 to 4: Central–East = 1 but Central–West = 4

plan ordinal mapping: Basic → 0, Plus → 1, Premium → 2  (order is real; equal gaps are an assumption)
   churn rate by plan: Basic 38.1%, Plus 26.4%, Premium 7.3%

== Sampling ==

churn rate in all 400 members: 26.5%
1000 samples of 40 members (10%) each:
   simple random  mean 26.8%   sd 6.5%   range 5.0%–45.0%   off by > 10 points: 12.5%
   stratified     mean 27.5%   sd 0.0%   range 27.5%–27.5%   off by > 10 points: 0.0%

a rare group (Premium members who churned: 8 of 400) is missing entirely from 44.4% of simple random samples of 40

== PCA ==

5 standardized attributes (income logged first): age, income, months_member, distance_km, visits_per_month
   comp  eigenvalue  explained  cumulative   loadings (age, income, months, distan, visits)
   PC1       1.749     34.9%      34.9%     +0.63  +0.46  +0.59  -0.08  +0.18
   PC2       1.135     22.6%      57.5%     +0.20  -0.09  +0.16  +0.72  -0.65
   PC3       0.860     17.2%      74.7%     -0.02  -0.27  +0.09  +0.62  +0.74
   PC4       0.826     16.5%      91.2%     -0.13  +0.81  -0.47  +0.31  +0.08
   PC5       0.443      8.8%     100.0%     +0.74  -0.23  -0.63  -0.05  +0.05

without standardizing, PC1 explains 100.0% of the variance and is 1.000 × income: the attribute with the largest units wins

== Prepare: fit on training data, apply to both ==
   wrote output\members_train.csv: 300 rows × 13 columns
   wrote output\members_test.csv: 100 rows × 13 columns
   scalers fitted on training rows only: age μ=38.21 σ=10.44, log_income μ=10.76 σ=0.44, …
```

(The stratified rate is 27.5% rather than 26.5% because 26.5% of 40 is 10.6 churners, rounded to 11.)

## ✅ Checkpoints

- [ ] `selftest` passes: eigenvalues 3.58 and 0.42, and cuts at 4.5 and 8.5
- [ ] You can explain why equal-width binning puts 397 of 400 members in one bin
- [ ] Income skewness drops from 9.55 to 0.56 after the log transform
- [ ] Stratified samples have a standard deviation of 0.0% for the churn rate; simple random samples have 6.5%
- [ ] Four components are needed to pass 90% of the variance

## 📦 Deliverables

1. Your answers to Parts A–C (one to three sentences each, with the numbers that support them).
2. The two files written by `prepare`, plus a short list of every parameter learned from the training rows.

## 🚀 Extensions

- Add **robust scaling**, `(v − median) / IQR`, and compare it with the z-score on income. Which one keeps the bulk of members spread out?
- Implement a **wrapper** feature-selection step: for each subset of the five numeric attributes, score a simple classifier (for example, the 1R learner from Project 04) and report the best subset.
- Run **progressive sampling**: sample 5%, 10%, 20%, 40%, 80% of the members and plot how the estimated churn rate and its spread change with size.

---

<div align="center" markdown>

[← 01 · Data Quality Profiler](../01-data-quality-profiler/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 03 · Similarity Search →](../03-similarity-search/README.md)

</div>
