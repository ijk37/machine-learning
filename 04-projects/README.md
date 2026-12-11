# 🛠️ Projects

<div align="center" markdown>

![Machine Learning](../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/04_%C2%B7_Projects-12_hands--on_labs-3B4BA8?style=for-the-badge&labelColor=5E0F3A" alt="Projects">

[Home](../index.md) &nbsp;|&nbsp; [Notes](../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../03-quiz/) &nbsp;|&nbsp; [Resources](../05-resources/README.md)

</div>

**12 projects** that turn the notes into working code. Eleven are labs that build an algorithm from scratch and then test what the notes claim about it; the twelfth is a capstone study that ends in a written report.

- **Standard-library Python only.** Every script runs on a plain Python 3.10+ install: no `pip install`, no NumPy, no internet. Nothing is hidden inside a library call, so you can read every line of every algorithm.
- **Invented, seeded data.** Each project's `make_data.py` generates its datasets with a fixed seed. No real people are described, and everyone gets the same numbers.
- **Checked output.** Each README shows the real output of its script, and projects 02–12 add a `selftest` that checks the code against known answers, most of them the worked solutions in the [exercises](../02-exercises/README.md).

> [!TIP]
> Read the matching notes first, then **predict before you run**: write down which model you expect to win, or where you expect the error to bottom out, and compare. The surprises are where the learning is.

---

## Project index

| # | Project | Modules | What you build and measure |
|--:|---------|:-------:|----------------------------|
| 01 | [Data Quality Profiler](01-data-quality-profiler/README.md) | 02–03 | profile a messy customer file (missing values, impossible ages, duplicates, inconsistent codes) and clean it with explicit rules |
| 02 | [Preprocessing Toolkit](02-preprocessing-toolkit/README.md) | 03 | binning with entropy-based cut points, scaling and the leakage trap, encoding, stratified sampling, and PCA from scratch |
| 03 | [Similarity Search](03-similarity-search/README.md) | 04 | Minkowski distances, and SMC against Jaccard against cosine on baskets and reviews: recommendations that change with the measure |
| 04 | [Rule Learner](04-rule-learner/README.md) | 05 | ZeroR, 1R, and a sequential-covering rule learner with FOIL gain and RIPPER-style pruning |
| 05 | [Decision Tree from Scratch](05-decision-tree-from-scratch/README.md) | 06 | entropy, Gini and gain ratio; depth sweeps; pessimistic and reduced-error pruning; the ID-column trap |
| 06 | [Naive Bayes Spam Filter](06-naive-bayes-spam-filter/README.md) | 07 | multinomial Naive Bayes with smoothing, per-word explanations, thresholds, and log-space arithmetic |
| 07 | [k-NN & Choosing k](07-knn-and-choosing-k/README.md) | 07–08 | k chosen by stratified cross-validation, decision maps, the cost of not scaling, irrelevant attributes, a k-d tree |
| 08 | [Evaluation Lab](08-evaluation-lab/README.md) | 08 | confusion matrices, ROC curves and AUC, cost-based thresholds, holdout against cross-validation, data dredging |
| 09 | [Linear Regression Lab](09-linear-regression-lab/README.md) | 09 | least squares three ways, gradient descent on raw and standardized inputs, SGD, polynomial overfitting |
| 10 | [Perceptron & Logistic Regression](10-perceptron-and-logistic-regression/README.md) | 09–10 | the perceptron on separable, noisy and XOR data; logistic regression recovering a known model |
| 11 | [Neural Network from Scratch](11-neural-network-from-scratch/README.md) | 10 | backpropagation with a gradient check; XOR, restarts and symmetry; spirals; early stopping; vanishing gradients |
| 12 | [Capstone: Classification Study](12-capstone-classification-study/README.md) | all | seven models under repeated stratified cross-validation, a screening threshold, nested CV, and a written report |

## Recommended order

| When | Projects | Why |
|------|----------|-----|
| Alongside Modules 02–04 | 01 → 02 → 03 | data quality, preprocessing and proximity: the groundwork every model relies on |
| Alongside Modules 05–07 | 04 → 05 → 06 → 07 | one classic classifier from each family, built and stress-tested |
| Alongside Module 08 | 08 | how to measure all of them honestly |
| Alongside Modules 09–10 | 09 → 10 → 11 | from a fitted line to a trained network |
| After Module 10 | 12 | brings everything together; you can start Parts A and B once you reach Module 08 |

## Running a project

```bash
cd 04-projects/07-knn-and-choosing-k
python knn.py selftest
python knn.py demo
```

Every script from Project 02 onward takes a command (`python <script>.py --help` lists them), and `demo` runs them all; Project 01 runs as `python profile_data.py customers.csv`, with `--clean` to write a cleaned copy. On Windows, use `python` or `py` in PowerShell; every script sets UTF-8 output, so symbols such as σ and ≤ print correctly in the console.

The datasets are included, and `python make_data.py` regenerates them identically. Files a script writes (the `output/` folders) are ignored by Git and recreated on the next run. Most demos finish in a second or two, and Projects 05, 07 and 09 in about ten; Projects 11 and 12 train many networks in pure Python and take about 40 seconds.

---

<div align="center" markdown>

[← Quiz Hub](../03-quiz/) &nbsp;|&nbsp; [Home](../index.md) &nbsp;|&nbsp; [Resources →](../05-resources/README.md)

</div>
