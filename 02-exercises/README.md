# ✏️ Exercises

<div align="center" markdown>

![Machine Learning](../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/02_%C2%B7_Exercises-10_sets_%C2%B7_full_solutions-3B4BA8?style=for-the-badge&labelColor=5E0F3A" alt="Exercises">

[Home](../index.md) &nbsp;|&nbsp; [Notes](../01-notes/README.md) &nbsp;|&nbsp; [Quiz Hub](../03-quiz/) &nbsp;|&nbsp; [Projects](../04-projects/README.md) &nbsp;|&nbsp; [Resources](../05-resources/README.md)

</div>

**10 practice sets**, one per module, each with 7–9 questions and a **complete worked solution**. Every set mixes:

- **Computation by hand:** z-scores, distances, FOIL gain, entropy and Gini, Bayes' theorem, AUC, least squares, a backpropagation step; every number checked by computation
- **Classification of concepts:** scales of measurement, task types, which metric fits which problem, which proximity measure fits which data
- **Diagnosis:** spotting leakage, overfitting, misread confusion matrices, and spurious patterns
- **Design decisions:** encoding inputs, choosing k, pruning a tree, designing a network's input and output layers

Sets 05, 06, and 07 share one small loan dataset, so you can watch the same 12 records pass through rule learners, decision trees, and Naive Bayes, and compare what each method makes of them.

> [!TIP]
> **Attempt each question before reading the solution.** The solutions explain *why* as well as *what*, including the common traps, so they're worth reading even after you get the answer right.

---

## Part I · Data

| Set | Focus |
|-----|-------|
| [01 · Foundations](01-foundations-exe.md) | What counts as data mining, naming the task, supervised vs unsupervised, spurious patterns, the process, ethics, the majority-class baseline |
| [02 · Data & Data Quality](02-data-exe.md) | Measurement scales, which statistics are meaningful, types of data sets, IQR and z-score outliers, placeholder zeros, cleaning a table, precision vs bias |
| [03 · Data Preprocessing](03-preprocessing-exe.md) | Stratified sampling, equal-width and equal-frequency binning, encoding, min-max and z-score normalization, finding leakage, aggregation, dimensionality |
| [04 · Similarity & Distance](04-similarity-exe.md) | Minkowski distances, SMC vs Jaccard, cosine similarity, Jaccard on sets, how units change the nearest neighbor, picking a measure, mixed attributes, metric properties |

## Part II · Classification

| Set | Focus |
|-----|-------|
| [05 · Rule-Based Classification](05-rule-based-exe.md) | Coverage and accuracy, mutually exclusive and exhaustive rules, decision-list order, 1R, two steps of FOIL gain, RIPPER pruning, rules from a tree |
| [06 · Decision Trees](06-decision-trees-exe.md) | Entropy, Gini, and error; information gain and Gini split; gain ratio and the ID trap; the best income threshold; growing the full tree; pessimistic and reduced-error pruning |
| [07 · Bayes & Nearest Neighbors](07-bayes-knn-exe.md) | Bayes' theorem, the base-rate trap, Naive Bayes by hand, Laplace smoothing, Gaussian likelihoods, k-NN with k = 1, 3, 5, distance weighting, scaling |
| [08 · Evaluation & Overfitting](08-evaluation-exe.md) | Confusion-matrix metrics, matrix orientation, choosing a metric, accuracy vs cost, ROC and AUC from scores, cross-validation counts, complexity curves, multiple comparisons |

## Part III · Regression, Linear Models & Neural Networks

| Set | Focus |
|-----|-------|
| [09 · Regression & Linear Models](09-regression-linear-models-exe.md) | Least squares by hand, SSE/RMSE/MAE/R², learning rates in gradient descent, a batch gradient step, discriminants and distance, the perceptron algorithm, logistic regression and odds, cross-entropy |
| [10 · Neural Networks & Deep Learning](10-neural-networks-exe.md) | Logic gates and why XOR fails, a hidden-layer XOR network, the perceptron rule, counting parameters, a forward pass, one backpropagation step, activations, early stopping and dropout, input and output design |

---

<div align="center" markdown>

[← Notes](../01-notes/README.md) &nbsp;|&nbsp; [Quiz Hub →](../03-quiz/)

</div>
