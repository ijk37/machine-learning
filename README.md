# 🧠 Machine Learning

<div align="center">

![Machine Learning](assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

[![Notes](https://img.shields.io/badge/%F0%9F%93%98_Notes-36_lessons-9B1B5F?style=for-the-badge&labelColor=5E0F3A)](https://ijk37.com/machine-learning/01-notes/)
[![Exercises](https://img.shields.io/badge/%E2%9C%8F%EF%B8%8F_Exercises-10_sets-3B4BA8?style=for-the-badge&labelColor=5E0F3A)](https://ijk37.com/machine-learning/02-exercises/)
[![Quizzes](https://img.shields.io/badge/%F0%9F%A7%AA_Quizzes-318_questions-9B1B5F?style=for-the-badge&labelColor=5E0F3A)](https://ijk37.com/machine-learning/03-quiz/)
[![Projects](https://img.shields.io/badge/%F0%9F%9B%A0%EF%B8%8F_Projects-12_labs-9B1B5F?style=for-the-badge&labelColor=5E0F3A)](https://ijk37.com/machine-learning/04-projects/)

[![Python](https://img.shields.io/badge/Python-standard_library_only-3B4BA8?style=flat-square&labelColor=5E0F3A)](#)
[![Algorithms](https://img.shields.io/badge/Algorithms-built_from_scratch-3B4BA8?style=flat-square&labelColor=5E0F3A)](#)
[![Data](https://img.shields.io/badge/Data-synthetic_%26_seeded-3B4BA8?style=flat-square&labelColor=5E0F3A)](#)

</div>

A complete, general-purpose **data mining and machine learning** course organized into **notes, exercises, quizzes, and projects**, built for self-study, classroom teaching, team training, or a refresher. It runs from data itself (attribute types, data quality, preprocessing, similarity) through the classic classifiers and how to evaluate them honestly, to regression, logistic regression and neural networks. Browsable here on GitHub, and published as a polished site at **[ijk37.com/machine-learning](https://ijk37.com/machine-learning/)**.

> [!TIP]
> Every project runs on the **Python standard library alone**: no `pip install` needed to run the labs, and every algorithm is written out in full.

---

## Explore

| Section | What's inside |
|---------|---------------|
| 📘 [**Notes**](01-notes/README.md) | 36 lessons across 10 modules, each with worked numbers checked by computation, a Quick Reference table, and Common Mistakes |
| ✏️ [**Exercises**](02-exercises/README.md) | 10 practice sets mirroring the modules, every question with a full worked solution |
| 🧪 [**Quiz Hub**](03-quiz/) | 318 multiple-choice questions: a quiz for every module, plus 3 cumulative mixed quizzes |
| 🛠️ [**Projects**](04-projects/README.md) | 12 hands-on labs: data cleaning, preprocessing, similarity search, rule learners, decision trees, Naive Bayes, k-NN, evaluation, regression, neural networks, and a capstone study |
| 📦 [**Resources**](05-resources/README.md) | Textbooks, public datasets, and tools |

---

## Repository Structure

```
machine-learning/
├── 01-notes/          — 36 topic notes (Markdown), one file per concept
├── 02-exercises/      — 10 practice sets with full solutions, one per module
├── 03-quiz/           — Static interactive quiz app (HTML + JS, no server)
├── 04-projects/       — 12 standalone labs (Python standard library, seeded synthetic data)
└── 05-resources/      — References; original course files stay local and untracked
```

---

## Modules

| # | Part | Module | Focus |
|---|------|--------|-------|
| 01 | Data | **Foundations of Data Mining** | Definitions, the main tasks, supervised vs unsupervised learning, the CRISP-DM process, ethics and re-identification |
| 02 | Data | **Data & Data Quality** | Attribute types and scales, kinds of data sets, noise, outliers, missing values, duplicates |
| 03 | Data | **Data Preprocessing** | Sampling, binning and entropy-based discretization, encoding, normalization, leakage, feature selection, PCA |
| 04 | Data | **Similarity & Distance** | Minkowski distances, SMC, Jaccard, cosine, correlation, mixed attribute types |
| 05 | Classification | **Rule-Based Classification** | The classification task, ZeroR, rule coverage and accuracy, 1R, sequential covering, FOIL, RIPPER |
| 06 | Classification | **Decision Trees** | Hunt's algorithm, entropy and Gini, information gain and gain ratio, continuous splits, pruning |
| 07 | Classification | **Bayes & Nearest Neighbors** | Bayes' theorem, Naive Bayes with smoothing, Gaussian likelihoods, k-NN, scaling, k-d trees |
| 08 | Classification | **Evaluation & Overfitting** | Confusion matrices, precision and recall, ROC and AUC, costs, cross-validation, nested CV, overfitting |
| 09 | Models | **Regression & Linear Models** | Least squares, gradient descent, regression metrics, linear discriminants, the perceptron, logistic regression |
| 10 | Models | **Neural Networks & Deep Learning** | Neurons and XOR, multilayer networks, backpropagation, training practice, dropout and early stopping, CNNs to transformers |

---

## How to Use

1. **Read a notes file** in [`01-notes/`](01-notes/README.md): the concept, how it works with worked numbers, then the Quick Reference.
2. **Open the matching exercise set** in [`02-exercises/`](02-exercises/README.md): attempt each question before reading the solution.
3. **Test yourself** in the [Quiz Hub](03-quiz/): a fresh random set each attempt.
4. **Build a project** in [`04-projects/`](04-projects/README.md): each lab has a brief, checkpoints, and a working reference script whose real output is in its README.

### Run a project

```bash
cd 04-projects/11-neural-network-from-scratch
python network.py selftest
python network.py demo
```

### Build the site locally

```bash
pip install -r requirements.txt
python tools/finalize.py
python -m mkdocs serve
```

---

## Live Site

This repository is published with **Material for MkDocs** and deployed to GitHub Pages at **[ijk37.com/machine-learning](https://ijk37.com/machine-learning/)**. The same Markdown files render both on GitHub and on the site. See [`assets/site_design.md`](assets/site_design.md) for how the dual repo-and-site setup works.

> Built with 🍇🔷: berry `#9B1B5F` and indigo `#3B4BA8`.
