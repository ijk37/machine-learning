# 01 · Exercises: Foundations of Data Mining

> **Notes reference:** [01-01](../01-notes/01-01-what-is-data-mining.md) · [01-02](../01-notes/01-02-data-mining-tasks.md) · [01-03](../01-notes/01-03-process-and-ethics.md)
>
> **Quiz:** [Module 01 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=01)

---

## Q1: Is it data mining?

For each activity, say whether it is data mining, and why.

1. Sorting this month's orders by total value to find the ten largest.
2. Discovering that customers who contact support twice in a month are three times as likely to cancel.
3. Looking up a patient's last blood-pressure reading.
4. Grouping news articles by topic without any predefined topic list.
5. Computing the average delivery time per region for a dashboard.
6. Learning which combinations of sensor readings precede a machine failure.

**Solution**

```text
1. No   — retrieval and sorting of known facts; nothing previously unknown is discovered.
2. Yes  — a non-trivial, previously unknown, useful pattern (predictive of churn).
3. No   — a database query.
4. Yes  — clustering: discovering structure without labels.
5. No   — descriptive reporting (a summary statistic), not pattern discovery.
6. Yes  — a predictive pattern learned from data (classification / anomaly detection).
```

The test is the definition: **non-trivial** extraction of **implicit, previously unknown, potentially useful** information. Queries and summaries of what you already know don't qualify.

---

## Q2: Name the task

Name the data mining task (classification, regression, clustering, association analysis, or anomaly detection) for each:

1. Predict tomorrow's electricity demand in megawatts.
2. Decide whether a loan applicant is low risk or high risk.
3. Find products that are frequently bought together.
4. Flag a server whose network traffic suddenly looks unlike any other day.
5. Split a customer base into groups for targeted marketing.
6. Read a handwritten digit and output 0–9.
7. Estimate a house's sale price from its size and location.
8. Spot unusual insurance claims for an investigator to review, with no history of confirmed fraud.

**Solution**

| # | Task | Why |
|---|------|-----|
| 1 | Regression | Numeric target |
| 2 | Classification | Two predefined classes |
| 3 | Association analysis | Co-occurrence of items |
| 4 | Anomaly detection | Very different from normal behavior |
| 5 | Clustering | Groups discovered, not predefined |
| 6 | Classification | Ten predefined classes |
| 7 | Regression | Numeric target |
| 8 | Anomaly detection | No labels; looking for records unlike the rest |

Items 4 and 8 would become **classification** if you had a reliable labeled history of past incidents.

---

## Q3: Supervised or unsupervised? Eager or lazy?

1. Which of the tasks in Q2 are supervised?
2. A colleague says k-nearest neighbors "trains instantly but predicts slowly". Explain why, and name the term for this kind of learner.
3. Name two eager learners and explain where their work happens.

**Solution**

1. **Supervised:** 1, 2, 6, 7 (classification and regression need a labeled target). **Unsupervised:** 3, 4, 5, 8.
2. k-NN stores the training records and builds no model, so "training" is just saving the data. At prediction time it must compute the distance to every stored record. It's a **lazy** (instance-based) learner.
3. Decision trees and Naive Bayes (also rule learners and neural networks). They do their work **up front**: building a tree or counting class-conditional frequencies during training. Prediction is then a quick walk down the tree or a short product of probabilities.

---

## Q4: Spurious patterns

An analyst tests **1,000** candidate rules on a dataset where, in truth, none of them is real. Each candidate has a **1%** chance of looking "significant" purely by luck.

1. How many false discoveries should the analyst expect?
2. What is the probability that at least one candidate looks significant?
3. What does this have to do with overfitting?

**Solution**

```text
1. Expected false discoveries = 1,000 × 0.01 = 10

2. P(at least one) = 1 − P(none) = 1 − 0.99^1000 ≈ 1 − 0.0000432 ≈ 0.99996
   It is practically certain that something will look significant.
```

3. This is the **multiple comparison** problem. Algorithms that search many candidate splits or rules and keep the best one will find patterns that fit the sample by chance. Those patterns don't hold on new data, so the model looks better on training data than it really is: overfitting ([08-04](../01-notes/08-04-overfitting-and-model-selection.md)). The defense is to evaluate on data that played no part in the search.

---

## Q5: The process

Put these activities in process order, and label each with its step (understand, collect, prepare, model, evaluate, deploy):

a. Replace the placeholder value `-999` in the income column with "missing".
b. Agree with the business that a false alarm costs far less than a missed fraud.
c. Compare a decision tree and Naive Bayes with 10-fold cross-validation.
d. Retrain the model each quarter as spending patterns change.
e. Join card transactions with account-holder records.
f. Train a decision tree with maximum depth 6.

**Solution**

```text
b → e → a → f → c → d
b: understand the problem    e: collect      a: prepare
f: model                     c: evaluate     d: deploy & monitor
```

In practice the arrows loop back: evaluation (c) often sends you back to preparation (a) or to the problem definition (b).

---

## Q6: Ethics

A hospital releases a "de-identified" dataset with names and record numbers removed. It still contains each patient's five-digit ZIP code, full date of birth, sex, and diagnosis.

1. Why is this dataset still risky?
2. A bank removes "race" from its loan model's inputs. Why might the model still discriminate?
3. Write one caveat that should accompany a model trained on 2021–2024 data from a single city.

**Solution**

1. ZIP code, birth date, and sex are **quasi-identifiers**. Together they're unique for most people, so joining this file with a public record that contains names and the same three fields (a voter list, say) re-identifies the patients and exposes their diagnoses.
2. Other attributes can act as **proxies**: postal area, first language, school attended, or shopping patterns can correlate with race, so the model can reconstruct it indirectly. Training on historically biased decisions adds a second route.
3. For example: *"Trained and validated on 2021–2024 applications from one city. Performance on other regions, on later periods, or after changes in the application form has not been tested."*

---

## Q7: The baseline

A churn model is **85%** accurate on test data. In that test data, **85%** of customers did not churn.

1. What does the model's accuracy tell you?
2. What should you compare it with, and what else should you report?

**Solution**

1. Very little. A trivial classifier that predicts "no churn" for everyone (**ZeroR**) is also 85% accurate. The model may have learned nothing about churners.
2. Compare it with the **majority-class baseline**, and report metrics that focus on the churners: recall (what fraction of churners it catches), precision (what fraction of flagged customers really churn), and F1, ideally from a confusion matrix ([08-01](../01-notes/08-01-confusion-matrix-and-metrics.md)).

---

⬅️ Previous: [All exercise sets](README.md)  
➡️ Next: [02 · Exercises: Data & Data Quality](02-data-exe.md)
