# 🧪 03 Quiz

<div align="center" markdown>

![Machine Learning](../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

[![Launch Quiz Hub](https://img.shields.io/badge/%E2%96%B6_Launch_Quiz_Hub-9B1B5F?style=for-the-badge&labelColor=5E0F3A)](https://ijk37.com/machine-learning/03-quiz/)

[Home](../index.md) &nbsp;|&nbsp; [Notes](../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../02-exercises/README.md) &nbsp;|&nbsp; [Projects](../04-projects/README.md)

</div>

Interactive multiple-choice quizzes for all **10 modules**, plus **3 cumulative mixed quizzes**. The theme is berry and indigo on a deep plum background. It's plain HTML + CSS + JavaScript, with **no server and no build step required**.

**Locally:** open `index.html` in any browser.

---

## 🧪 Module Quizzes

Every module holds a pool of 30–35 questions. Each attempt draws **15 at random**, re-drawn on every retry, and the answer options are reshuffled every time, so you can't memorize positions.

| # | Module | Bank | Per attempt |
|---|--------|------|-------------|
| 01 | Foundations of Data Mining | 32 | 15 |
| 02 | Data & Data Quality | 31 | 15 |
| 03 | Data Preprocessing | 33 | 15 |
| 04 | Similarity & Distance | 32 | 15 |
| 05 | Rule-Based Classification | 31 | 15 |
| 06 | Decision Trees | 31 | 15 |
| 07 | Bayes & Nearest Neighbors | 30 | 15 |
| 08 | Evaluation & Overfitting | 30 | 15 |
| 09 | Regression & Linear Models | 33 | 15 |
| 10 | Neural Networks & Deep Learning | 35 | 15 |

**318 module questions** in total. About one in five asks you to compute something (an entropy, a z-score, a FOIL gain, a posterior probability, a parameter count), so keep scratch paper handy.

## 🧩 Mixed Quizzes

Cumulative re-mixes sampled from the module pools. Each holds a pool larger than one attempt, so retries keep serving fresh questions.

| Quiz | Focus | Pool | Per attempt |
|------|-------|------|-------------|
| Mixed 1 | **Data**: modules 01–04 (foundations, data quality, preprocessing, similarity) | 48 | 30 |
| Mixed 2 | **Classification & evaluation**: modules 05–08 (rules, trees, Bayes, k-NN, evaluation) | 48 | 30 |
| Mixed 3 | **Comprehensive review**: all 10 modules | 90 | 40 |

---

## ⚙️ How It Works

```
03-quiz/
├── index.html          # hub: card grid → quiz.html?topic=<id>
├── quiz.html           # engine: navigator, timer, scoring, review
├── data.js             # TOPICS, QUIZ_CONFIG, QUESTIONS = {}, module 01
├── data-02.js … data-10.js
└── data-mixed-1.js … data-mixed-3.js   # loaded last; sample the module pools
```

Each question is one object:

```js
{ q: "Question?", options: ["A", "B", "C", "D"], answer: 1, explain: "Why B is correct." }
```

`answer` is the 0-based index into `options`. Add `?n=20` to a quiz URL to change how many questions an attempt draws.

**Validate the banks** (CI runs this on every push):

```bash
python tools/validate_quiz.py
```
