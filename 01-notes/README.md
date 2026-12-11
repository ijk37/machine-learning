# 📘 Notes

<div align="center" markdown>

![Machine Learning](../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/01_%C2%B7_Notes-10_modules_%C2%B7_36_lessons-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Notes">

[Home](../index.md) &nbsp;|&nbsp; [Exercises](../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../03-quiz/) &nbsp;|&nbsp; [Projects](../04-projects/README.md) &nbsp;|&nbsp; [Resources](../05-resources/README.md)

</div>

Structured data mining and machine learning notes: **36 lessons across 10 modules**, grouped into three parts. Part I covers **data**: what data mining is, attribute types and data quality, preprocessing, and similarity. Part II covers **classification**: rules, decision trees, Naive Bayes, k-nearest neighbors, and how to evaluate any classifier honestly. Part III covers **models built from weighted sums**: linear and logistic regression, linear discriminants, neural networks, and deep learning. Every lesson follows the same shape:

```text
Concept  →  How it works (diagrams, worked numbers)  →  Practical guidance
         →  Quick Reference table  →  Common Mistakes  →  link to Exercises / Project
```

Every worked number in the notes has been checked by computation. Each file links to its matching exercise set at the bottom, and to the previous and next lesson.

---

## Part I · Data

### 01 · Foundations of Data Mining

| File | Topic |
|------|-------|
| [01-01-what-is-data-mining.md](01-01-what-is-data-mining.md) | Why data mining exists, three definitions, its roots in statistics, ML, pattern recognition and databases, models and generalization, spurious patterns |
| [01-02-data-mining-tasks.md](01-02-data-mining-tasks.md) | Predictive vs descriptive; classification, regression, clustering, association, anomaly detection; supervised vs unsupervised; eager vs lazy |
| [01-03-process-and-ethics.md](01-03-process-and-ethics.md) | The end-to-end process (CRISP-DM), choosing an algorithm, re-identification, proxies and indirect discrimination, the questions to ask |

### 02 · Data & Data Quality

| File | Topic |
|------|-------|
| [02-01-attributes-and-scales.md](02-01-attributes-and-scales.md) | Objects and attributes; nominal, ordinal, interval, ratio; discrete vs continuous; asymmetric binary attributes |
| [02-02-types-of-data-sets.md](02-02-types-of-data-sets.md) | Record, document, transaction, graph and ordered data; dimensionality, sparsity, resolution |
| [02-03-data-quality.md](02-03-data-quality.md) | Noise, outliers (IQR and z-score), missing values and placeholders, duplicates, precision vs bias, a cleaning checklist |

### 03 · Data Preprocessing

| File | Topic |
|------|-------|
| [03-01-aggregation-and-sampling.md](03-01-aggregation-and-sampling.md) | Aggregation and change of scale; random, with/without replacement and stratified sampling; sample size; progressive sampling |
| [03-02-discretization-and-encoding.md](03-02-discretization-and-encoding.md) | Equal-width and equal-frequency binning, the outlier problem, entropy-based discretization, one-hot encoding, binarization |
| [03-03-normalization-and-transformation.md](03-03-normalization-and-transformation.md) | Min-max, z-score, decimal scaling, log transforms; fitting on training data only (leakage) |
| [03-04-dimensionality-and-feature-selection.md](03-04-dimensionality-and-feature-selection.md) | The curse of dimensionality; filter, wrapper and embedded selection; PCA with a worked example; feature creation |

### 04 · Similarity & Distance

| File | Topic |
|------|-------|
| [04-01-distance-measures.md](04-01-distance-measures.md) | Manhattan, Euclidean, supremum, the Minkowski family; metric properties; scaling first; Mahalanobis preview |
| [04-02-similarity-measures.md](04-02-similarity-measures.md) | SMC vs Jaccard, the shopping-basket trap, inner product, cosine similarity, correlation |
| [04-03-choosing-a-proximity-measure.md](04-03-choosing-a-proximity-measure.md) | A decision guide, magnitude vs pattern, mixed attribute types (Gower), what breaks proximity |

---

## Part II · Classification

### 05 · Rule-Based Classification

| File | Topic |
|------|-------|
| [05-01-classification-task.md](05-01-classification-task.md) | Definition, induction and deduction, training vs test sets, families of classifiers, the ZeroR baseline, decision boundaries |
| [05-02-rule-based-classifiers.md](05-02-rule-based-classifiers.md) | Rule anatomy, coverage and accuracy, mutually exclusive and exhaustive rules, decision lists, default rules |
| [05-03-learning-rules.md](05-03-learning-rules.md) | 1R, sequential covering, Learn-One-Rule, FOIL's information gain, RIPPER, rules from trees |

### 06 · Decision Trees

| File | Topic |
|------|-------|
| [06-01-hunts-algorithm-and-splits.md](06-01-hunts-algorithm-and-splits.md) | Tree anatomy, Hunt's algorithm, growing a tree step by step, test conditions for each attribute type |
| [06-02-impurity-measures.md](06-02-impurity-measures.md) | Entropy, Gini index, classification error; worked values; why error is a poor split criterion |
| [06-03-choosing-the-best-split.md](06-03-choosing-the-best-split.md) | Information gain, the many-values bias, gain ratio, Gini split, choosing a continuous threshold |
| [06-04-trees-in-practice.md](06-04-trees-in-practice.md) | Pre- and post-pruning, missing values, ID3 vs C4.5 vs CART, strengths and limits, ensembles |

### 07 · Bayes & Nearest Neighbors

| File | Topic |
|------|-------|
| [07-01-bayes-theorem.md](07-01-bayes-theorem.md) | Conditional probability, Bayes' theorem, the screening-test example, posterior, likelihood, prior and evidence |
| [07-02-naive-bayes.md](07-02-naive-bayes.md) | The independence assumption, a full worked example, the zero-count problem, Laplace and m-estimates, Gaussian likelihoods |
| [07-03-k-nearest-neighbors.md](07-03-k-nearest-neighbors.md) | Lazy learning, choosing k, distance-weighted voting, why scaling flips predictions, k-d trees, Voronoi boundaries |

### 08 · Evaluation & Overfitting

| File | Topic |
|------|-------|
| [08-01-confusion-matrix-and-metrics.md](08-01-confusion-matrix-and-metrics.md) | Confusion matrix, accuracy, precision, recall, specificity, FPR, F1, the imbalance trap, which metric when |
| [08-02-roc-and-cost-sensitive.md](08-02-roc-and-cost-sensitive.md) | Thresholds, building an ROC curve, AUC, cost matrices, cost-based thresholds, handling imbalance |
| [08-03-holdout-and-cross-validation.md](08-03-holdout-and-cross-validation.md) | Holdout, repeated holdout, k-fold and stratified CV, LOOCV, validation sets and nested CV |
| [08-04-overfitting-and-model-selection.md](08-04-overfitting-and-model-selection.md) | Under- and overfitting, the complexity curve, multiple comparisons, Occam's razor, pessimistic error, MDL |

---

## Part III · Regression, Linear Models & Neural Networks

### 09 · Regression & Linear Models

| File | Topic |
|------|-------|
| [09-01-linear-regression.md](09-01-linear-regression.md) | Simple and multiple regression, least squares, the closed form with a worked example, the normal equations |
| [09-02-gradient-descent.md](09-02-gradient-descent.md) | The update rule, a hand-worked example, learning-rate behavior, gradients for regression, batch vs SGD vs mini-batch |
| [09-03-evaluating-regression.md](09-03-evaluating-regression.md) | SSE, MSE, RMSE, MAE, R², residual plots, outliers and leverage |
| [09-04-linear-discriminants-and-perceptron.md](09-04-linear-discriminants-and-perceptron.md) | Discriminant functions, hyperplane geometry, the perceptron cost and algorithm with a trace, least-squares classification |
| [09-05-logistic-regression.md](09-05-logistic-regression.md) | The sigmoid, linear boundaries, odds and log-odds, cross-entropy and maximum likelihood, softmax |

### 10 · Neural Networks & Deep Learning

| File | Topic |
|------|-------|
| [10-01-neurons-and-perceptrons.md](10-01-neurons-and-perceptrons.md) | The artificial neuron, threshold perceptrons, logic gates, why XOR needs a hidden layer, the perceptron learning rule |
| [10-02-multilayer-networks-and-backprop.md](10-02-multilayer-networks-and-backprop.md) | MLP architecture, counting parameters, activations, loss functions, a full backpropagation step with numbers |
| [10-03-training-neural-networks.md](10-03-training-neural-networks.md) | Input and output design, architecture, initialization, the training loop, reading loss curves, regularization |
| [10-04-deep-learning.md](10-04-deep-learning.md) | What makes learning deep, SGD and mini-batches, dropout, early stopping, CNNs, RNNs and transformers |

---

<div align="center" markdown>

[← Home](../index.md) &nbsp;|&nbsp; [Exercises →](../02-exercises/README.md)

</div>
