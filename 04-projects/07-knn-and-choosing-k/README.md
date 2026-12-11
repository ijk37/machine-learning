# 🎯 Project 07: k-NN & Choosing k

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_07-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 07">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Modules:** 07 Bayes & Nearest Neighbors, 08 Evaluation · **Difficulty:** ⭐⭐⭐ · **Time:** 3–4 hours

---

## 🎯 Objective

Implement k-nearest neighbors, then answer the question every k-NN user faces: **which k?** Choose it honestly with stratified 10-fold cross-validation, test once, and draw the decision regions to *see* overfitting (k = 1) and underfitting (k = 101). Then measure the three things that quietly ruin k-NN: unscaled features, irrelevant attributes, and slow brute-force search.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| k-NN | predict the majority class of the k nearest training records |
| Small k / large k | jagged, noise-chasing boundaries / smooth boundaries that drift toward the majority class |
| Cross-validation | split the training data into 10 folds; each fold is tested once by a model trained on the other 9 |
| Stratified folds | each fold keeps the class proportions of the whole |
| Distance weighting | `w = 1/d²`: near neighbors count far more than distant ones |
| Scaling | without it, the feature with the largest spread decides every distance |
| k-d tree | a space-partitioning index that skips regions too far away to matter |

Read first: [07-03 k-Nearest Neighbors](../../01-notes/07-03-k-nearest-neighbors.md) and [08-03 Holdout & Cross-Validation](../../01-notes/08-03-holdout-and-cross-validation.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates `machines.csv` from a nonlinear fault region plus 7% label noise (seed 37) |
| `machines.csv` | 500 invented machines: temperature (°C), vibration (mm/s), humidity (%), and fault or normal |
| `knn.py` | k-NN, stratified cross-validation, the decision maps, a k-d tree, and every experiment |

The script holds out the same 150 test machines every time and never looks at them while choosing k.

## 🧩 Tasks

### Part A: Choosing k

1. Run `python knn.py selftest`. It reproduces the Module 07 exercise: k = 1, 3, 5 vote −, +, −, and weighting flips k = 3 back to −.
2. Run `python knn.py choose`. Which k does cross-validation choose? Look at the ± column: are k = 5, 9 and 11 really different, or is the choice partly luck?
3. k = 1 scores 100% on its own training data. Why is that number meaningless? (What is every training machine's nearest neighbor?)
4. Why must the test set stay untouched until k is chosen? Describe what goes wrong if you pick the k with the best **test** accuracy.

### Part B: Seeing the boundary

1. Run `python knn.py map`. Find the small pocket of cold-start faults (30–40 °C, 0.6–0.9 mm/s) in each map. Which k keeps it, and which k erases it?
2. In the k = 1 map, find two islands of `#` that are probably label noise. How can you tell noise from a real pocket?
3. Open `make_data.py` and draw the true fault region on paper. Which map is closest?

### Part C: What breaks k-NN

1. Run `python knn.py scaling`. Raw features score 80.0%, scaled ones 90.7%. Use the last line of output to explain why, and why min-max and z-score tie here.
2. Run `python knn.py irrelevant`. Each useless column costs accuracy. Explain why k-NN suffers more from irrelevant attributes than a decision tree would.
3. Run `python knn.py weighted`. Weighted voting with k = 101 beats majority voting with any k. Why does weighting rescue large k?
4. Run `python knn.py kdtree`. How many distance computations does the tree save? Why would the saving shrink if the data had 20 dimensions instead of 2?

## ▶️ Expected output (`python knn.py demo`)

```text
== Choosing k ==
choosing k by 10-fold cross-validation on the 350 training machines (z-scored temperature and vibration)
   k    CV accuracy   (± sd)    CV error  #
   1          88.6%   (±6.5%)      11.4%  ###########
   3          90.3%   (±4.7%)       9.7%  ##########
   5          91.1%   (±4.1%)       8.9%  #########
   7          90.3%   (±4.5%)       9.7%  ##########
   9          90.6%   (±5.2%)       9.4%  #########
   11         90.9%   (±5.0%)       9.1%  #########
   15         89.7%   (±4.1%)      10.3%  ##########
   21         88.9%   (±4.8%)      11.1%  ###########
   31         89.1%   (±4.4%)      10.9%  ###########
   51         87.1%   (±5.1%)      12.9%  #############
   101        80.9%   (±4.9%)      19.1%  ###################
   chosen k = 5; trained on all 350 training machines, it scores 90.7% on the 150 test machines (used once, now)
   for comparison, k = 1 scores 100.0% on its own training data and 88.0% on the test machines

== Decision maps ==
k = 1: training accuracy 100.0%, test accuracy 88.0%   (# = predicted fault; vibration up, temperature across)
   1.46 │····####··········#######···################################
        │················######···#··################################
        │················######··##################····##############
        │··············##############################################
   1.12 │·················##############·····########################
        │···················#####··#####····#########################
        │·························#··················################
        │··················####·······················###############
   0.79 │······##########····###····················#################
        │········#########···························################
        │········#######·····························################
        │··············································##############
   0.46 │·····················································###····
        │···###···········································#··········
        │··························#####·····························
        │···························###······························
   0.12 │·······##·············###···································
        │###·····················#···································
        └────────────────────────────────────────────────────────────
         20 °C                                              95 °C

k = 5: training accuracy 93.1%, test accuracy 90.7%   (# = predicted fault; vibration up, temperature across)
   1.46 │·················####·######################################
        │················############################################
        │················############################################
        │···············#############################################
   1.12 │···············#############################################
        │····················#########·······########################
        │············································################
        │············································################
   0.79 │··········####·####···························##############
        │········#######·····························################
        │·········#######····························################
        │············································################
   0.46 │·················································#####·####·
        │····························································
        │····························································
        │····························································
   0.12 │····························································
        │····························································
        └────────────────────────────────────────────────────────────
         20 °C                                              95 °C

k = 101: training accuracy 83.1%, test accuracy 74.0%   (# = predicted fault; vibration up, temperature across)
   1.46 │······················######################################
        │·······················#####################################
        │·························###################################
        │··························##################################
   1.12 │····························################################
        │································############################
        │··································##########################
        │······································######################
   0.79 │········································####################
        │····························································
        │····························································
        │····························································
   0.46 │····························································
        │····························································
        │····························································
        │····························································
   0.12 │····························································
        │····························································
        └────────────────────────────────────────────────────────────
         20 °C                                              95 °C

== Scaling ==
scaling (k = 5; scalers fitted on the training machines only):
   features                    raw   min-max   z-score
   temperature + vibration   80.0%     90.7%     90.7%
   temperature alone         66.0%
   standard deviations: temperature_c 22.09, vibration_mm_s 0.43
   between two random machines, temperature supplies 99.96% of the squared raw distance; vibration only matters among machines with almost equal temperatures

== Irrelevant attributes ==
irrelevant attributes (k = 5, z-scored):
   temperature + vibration        CV  91.1%   test  90.7%
   + humidity                     CV  90.9%   test  84.7%
   + humidity + 2 noise columns   CV  84.3%   test  78.0%
   + humidity + 5 noise columns   CV  77.7%   test  72.7%

== Weighted voting ==
majority voting versus distance weighting (w = 1/d²), 10-fold CV on the training machines:
   k     majority   weighted
   1        88.6%      88.6%
   5        91.1%      90.6%
   11       90.9%      91.1%
   31       89.1%      91.1%
   101      80.9%      92.0%
   weighting matters most for large k: far neighbors stop outvoting near ones

== k-d tree ==
k-d tree over 350 training points (2 dimensions), k = 5:
   brute force: 350 distances per query
   k-d tree:    25 distances per query on average (7% of brute force)
   same prediction as brute force on 150 of 150 test machines
```

The demo takes about ten seconds, mostly cross-validation.

## ✅ Checkpoints

- [ ] `selftest` passes (votes −, +, −; weighted k = 3 is − with 0.500 against 0.311)
- [ ] Cross-validation chooses k = 5 (91.1%), which scores 90.7% on the test machines
- [ ] The k = 101 map has lost the cold-start pocket and most of the hot, moderate-vibration region
- [ ] Scaling lifts test accuracy from 80.0% to 90.7%
- [ ] The k-d tree computes about 7% of the distances brute force needs

## 📦 Deliverables

1. Your annotated maps from Part B (mark the pocket, the noise islands and the true region).
2. Your answers to Parts A and C, each supported by numbers from your runs.

## 🚀 Extensions

- Use **leave-one-out** cross-validation to choose k and compare it with 10-fold: same k? How much slower?
- Learn **feature weights**: try weights from {0, 0.5, 1, 2} for each of the three original features and keep the combination with the best cross-validated accuracy. Does it learn to ignore humidity?
- Turn k-NN into a **regressor**: predict a machine's temperature from its vibration and humidity by averaging the neighbors' temperatures. How do you measure the error?
- Implement **edited nearest neighbors**: remove training machines whose own k nearest neighbors (excluding themselves) mostly disagree with them. How many go, and does k = 1 improve?

---

<div align="center" markdown>

[← 06 · Naive Bayes Spam Filter](../06-naive-bayes-spam-filter/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 08 · Evaluation Lab →](../08-evaluation-lab/README.md)

</div>
