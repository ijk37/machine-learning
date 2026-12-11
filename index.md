---
hide:
  - navigation
---

# Machine Learning

A complete, general-purpose course in **data mining and machine learning** that runs from **raw data to neural networks**. It starts with what data is and how to clean, transform and compare it. It then builds the classic classifiers (rules, decision trees, Naive Bayes, k-nearest neighbors) and shows how to evaluate any model honestly. It finishes with the models built from weighted sums: linear and logistic regression, the perceptron, and neural networks trained by backpropagation. Every module comes with worked numbers checked by computation, exercises with full solutions, and a quiz, and twelve hands-on projects build each algorithm from scratch in plain Python.

It's built to be used in more than one way: on your own, as a full course or a few modules within one, for training analysts, or as a refresher and reference. It assumes high-school algebra and a little Python; the few ideas it borrows from probability, calculus and linear algebra are introduced where they're used.

<div class="ml-hero-grid" markdown>

[:octicons-book-16: Notes](01-notes/README.md){ .ml-card .ml-card-notes }

[:octicons-pencil-16: Exercises](02-exercises/README.md){ .ml-card .ml-card-exercises }

[:octicons-checklist-16: Quiz Hub](03-quiz/index.html){ .ml-card .ml-card-quiz }

[:octicons-tools-16: Projects](04-projects/README.md){ .ml-card .ml-card-projects }

[:octicons-archive-16: Resources](05-resources/README.md){ .ml-card .ml-card-resources }

</div>

## Learning Flow

1. Read the module notes: the concept, how it works with worked numbers, and practical guidance.
2. Work through the matching exercise set (every question has a full solution).
3. Test yourself in the Quiz Hub; each attempt draws a fresh random set.
4. Build the module's project to see the algorithm run, and test the claims the notes make about it.

## Ways to Use It

| If you're... | Try this |
| --- | --- |
| **Learning on your own** | Follow the modules in order and use the learning flow above; every project shows its expected output, so you can check your own work. |
| **Teaching a course** | Use the 10 modules as the term plan, the exercise sets as practice or homework, the mixed quizzes as reviews, and the projects as assignments, with the capstone and its report template as the final project. Modules also stand alone, so you can lift just the ones you need. |
| **Training analysts** | Start with 02 Data Quality, 03 Preprocessing and 08 Evaluation, the modules that decide whether a model can be trusted, with Projects 01, 02 and 08. Add 07 and 09 for the most common models. |
| **Refreshing or reviewing** | Read each note's Quick Reference table, then take the module quizzes or the comprehensive review quiz to find the gaps. |

## Modules

| # | Part | Module | Covers | Start |
| --- | --- | --- | --- | --- |
| 01 | <span class="ml-part ml-part-data">Data</span> | **Foundations of Data Mining** | Definitions, the main tasks, supervised vs unsupervised learning, the CRISP-DM process, ethics and re-identification | [What Is Data Mining?](01-notes/01-01-what-is-data-mining.md) |
| 02 | <span class="ml-part ml-part-data">Data</span> | **Data & Data Quality** | Attribute types and scales, kinds of data sets, noise, outliers, missing values, duplicates | [Attributes & Scales](01-notes/02-01-attributes-and-scales.md) |
| 03 | <span class="ml-part ml-part-data">Data</span> | **Data Preprocessing** | Sampling, binning and entropy-based discretization, encoding, normalization, leakage, feature selection, PCA | [Aggregation & Sampling](01-notes/03-01-aggregation-and-sampling.md) |
| 04 | <span class="ml-part ml-part-data">Data</span> | **Similarity & Distance** | Minkowski distances, SMC, Jaccard, cosine, correlation, mixed attribute types | [Distance Measures](01-notes/04-01-distance-measures.md) |
| 05 | <span class="ml-part ml-part-class">Classification</span> | **Rule-Based Classification** | The classification task, ZeroR, rule coverage and accuracy, 1R, sequential covering, FOIL, RIPPER | [The Classification Task](01-notes/05-01-classification-task.md) |
| 06 | <span class="ml-part ml-part-class">Classification</span> | **Decision Trees** | Hunt's algorithm, entropy and Gini, information gain and gain ratio, continuous splits, pruning | [Hunt's Algorithm](01-notes/06-01-hunts-algorithm-and-splits.md) |
| 07 | <span class="ml-part ml-part-class">Classification</span> | **Bayes & Nearest Neighbors** | Bayes' theorem, Naive Bayes with smoothing, Gaussian likelihoods, k-NN, scaling, k-d trees | [Bayes' Theorem](01-notes/07-01-bayes-theorem.md) |
| 08 | <span class="ml-part ml-part-class">Classification</span> | **Evaluation & Overfitting** | Confusion matrices, precision and recall, ROC and AUC, costs, cross-validation, nested CV, overfitting | [Confusion Matrix & Metrics](01-notes/08-01-confusion-matrix-and-metrics.md) |
| 09 | <span class="ml-part ml-part-models">Models</span> | **Regression & Linear Models** | Least squares, gradient descent, regression metrics, linear discriminants, the perceptron, logistic regression | [Linear Regression](01-notes/09-01-linear-regression.md) |
| 10 | <span class="ml-part ml-part-models">Models</span> | **Neural Networks & Deep Learning** | Neurons and XOR, multilayer networks, backpropagation, training practice, dropout and early stopping, CNNs to transformers | [Neurons & Perceptrons](01-notes/10-01-neurons-and-perceptrons.md) |

## Twelve Hands-On Projects

| # | Project | Module | You build |
| --- | --- | --- | --- |
| 01 | [Data Quality Profiler](04-projects/01-data-quality-profiler/README.md) | 02–03 | A profiler and rule-based cleaner for a messy customer file |
| 02 | [Preprocessing Toolkit](04-projects/02-preprocessing-toolkit/README.md) | 03 | Binning, scaling without leakage, encoding, stratified sampling, PCA |
| 03 | [Similarity Search](04-projects/03-similarity-search/README.md) | 04 | Recommendations under Minkowski, SMC, Jaccard and cosine measures |
| 04 | [Rule Learner](04-projects/04-rule-learner/README.md) | 05 | ZeroR, 1R, and sequential covering with FOIL gain and pruning |
| 05 | [Decision Tree from Scratch](04-projects/05-decision-tree-from-scratch/README.md) | 06 | Entropy, Gini and gain ratio trees, with two kinds of pruning |
| 06 | [Naive Bayes Spam Filter](04-projects/06-naive-bayes-spam-filter/README.md) | 07 | A smoothed multinomial filter that explains every decision |
| 07 | [k-NN & Choosing k](04-projects/07-knn-and-choosing-k/README.md) | 07–08 | k by cross-validation, decision maps, scaling effects, a k-d tree |
| 08 | [Evaluation Lab](04-projects/08-evaluation-lab/README.md) | 08 | Metrics, ROC and AUC, cost-based thresholds, holdout vs CV |
| 09 | [Linear Regression Lab](04-projects/09-linear-regression-lab/README.md) | 09 | Least squares three ways, gradient descent, overfitting polynomials |
| 10 | [Perceptron & Logistic Regression](04-projects/10-perceptron-and-logistic-regression/README.md) | 09–10 | Both classifiers on separable, noisy and XOR data |
| 11 | [Neural Network from Scratch](04-projects/11-neural-network-from-scratch/README.md) | 10 | Backpropagation with a gradient check, early stopping, vanishing gradients |
| 12 | [Capstone: Classification Study](04-projects/12-capstone-classification-study/README.md) | all | Seven models compared fairly, a screening threshold, and a report |

## Quick Links

- [All 36 notes](01-notes/README.md)
- [All 10 exercise sets](02-exercises/README.md)
- [Interactive quizzes](03-quiz/index.html)
- [12 hands-on projects](04-projects/README.md)
- [Course resources](05-resources/README.md)

---

Companion courses: **[Statistics & Probability](https://ijk37.com/statistics-probability/)** · **[Python Fundamentals](https://ijk37.com/python-fundamentals/)** · More in the **[Data Science & AI hub](https://ijk37.com/data-science-ai/)**
