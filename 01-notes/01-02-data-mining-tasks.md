# 01-02: Data Mining Tasks

Before choosing an algorithm you have to name the **task**: what kind of question are you asking the data? The same customer table can answer "Will this customer leave?", "How much will they spend?", "Which customers are alike?", and "Which products sell together?", and each question needs a different family of methods. This lesson maps out those families and the vocabulary used throughout the course.

---

## Predictive vs. Descriptive

Every data mining task falls into one of two broad groups.

| | **Predictive** methods | **Descriptive** methods |
|---|---|---|
| **Goal** | Use some attributes to predict an unknown or future value of another attribute | Find human-interpretable patterns that describe the data |
| **Needs a target?** | Yes: a label to predict | No |
| **Main tasks** | Classification, regression | Clustering, association analysis, anomaly detection |
| **Typical question** | "Will this applicant repay the loan?" | "What natural groups of applicants exist?" |

---

## The Five Core Tasks

### 1. Classification (predictive, categorical target)

Learn a model that assigns each record to one of a fixed set of **classes**.

- **Spam filtering:** email → {spam, not spam}
- **Fraud detection:** label past card transactions as fraud or legitimate, learn from the account holder's habits (when, where, and what they buy), then score new transactions as they happen.
- **Medical screening:** patient measurements → {disease, healthy}
- **Credit scoring:** income and savings → {low risk, high risk}. A learned model can be as simple as a single rule: *IF income > θ₁ AND savings > θ₂ THEN low risk ELSE high risk*.
- **Astronomy:** classify faint objects in sky-survey images as stars or galaxies from dozens of measured image features. Automated classification of this kind has turned up objects that human inspection had missed.

Modules 05–07 cover classification algorithms; Module 08 covers how to evaluate them.

### 2. Regression (predictive, numeric target)

Predict a **continuous** value from the other attributes, assuming some linear or nonlinear dependency.

- Price of a used car from its age, mileage, and engine size
- Wind speed from temperature, humidity, and air pressure
- Performance of a computer configuration from its cycle time, memory, and cache size

A model like `price = w₀ + w₁·age + w₂·mileage` is a regression model; the weights `w` are learned from data. Module 09 covers it.

### 3. Clustering (descriptive)

Find **groups** of records that are similar to each other and different from records in other groups, without any labels.

- Market segmentation: group customers by purchasing behavior, then design a campaign per group
- Document clustering: group news articles by topic based on the words they share

Clustering depends entirely on how you measure similarity, which is why Module 04 matters.

### 4. Association analysis (descriptive)

Find items or attribute values that **occur together** more often than chance.

```text
Transactions                    Discovered rule
1: bread, milk                  {diapers, milk} → {beer}
2: beer, bread, eggs            "Customers who buy diapers and milk
3: beer, diapers, milk, cola     often also buy beer."
4: beer, bread, diapers, milk
5: diapers, milk, cola
```

Uses: product placement, cross-selling, finding sets of genes that are active together.

### 5. Anomaly detection (descriptive)

Find records that are **very different** from the rest.

- Credit card fraud, network intrusion, equipment faults, unusual sensor readings

Here the outliers are the point of the analysis, not noise to be removed (see [02-03](02-03-data-quality.md)).

> [!NOTE]
> This course teaches classification and regression in depth. Clustering, association analysis and anomaly detection are introduced here so you can recognize them, but their algorithms aren't covered in later modules.

---

## Supervised vs. Unsupervised Learning

The machine learning community describes the same split by whether the training data has labels.

| | Supervised learning | Unsupervised learning |
|---|---|---|
| **Training data** | Records **with** the correct label (the "supervisor") | Records **without** labels |
| **Tasks** | Classification, regression | Clustering, association, much anomaly detection |
| **Success measured by** | Accuracy of predictions on new labeled data | Quality and usefulness of the discovered structure |

```text
Supervised:    (x, y), (x, y), (x, y) ...  ──►  learn f so that f(x) ≈ y
Unsupervised:   x,      x,      x     ...  ──►  find structure among the x's
```

> [!TIP]
> Ask "Is there a column I'm trying to predict?" If yes, the task is supervised. If the target is a category, it's classification; if it's a number, it's regression.

---

## Classic Toy Problems

Textbooks reuse a few tiny datasets because you can see every record at once. You'll meet problems shaped like these throughout the course:

| Shape of the problem | Attributes | Target | Task |
|----------------------|------------|--------|------|
| **Play-the-game weather** | Outlook, temperature, humidity, windy | Play? yes/no | Classification with categorical attributes |
| **Flower species** | Sepal and petal length and width (cm) | One of three species | Classification with numeric attributes |
| **Tax cheating** | Refund, marital status, taxable income | Cheat? yes/no | Classification with mixed attributes |
| **CPU performance** | Cycle time, memory, cache, channels | Performance score | Regression |

A learned model for the weather problem might be an **ordered list of rules**:

```text
IF outlook = sunny AND humidity = high  THEN play = no
IF outlook = rainy AND windy = true     THEN play = no
IF outlook = overcast                   THEN play = yes
IF humidity = normal                    THEN play = yes
OTHERWISE                               play = yes
```

That's a rule-based classifier, the subject of Module 05.

---

## Eager vs. Lazy Learners

One more distinction you'll use when comparing classifiers:

| | Eager learners | Lazy learners |
|---|---|---|
| **When the work happens** | Build a model up front, during training | Store the training data; do the work at prediction time |
| **Examples** | Decision trees, rule learners, Naive Bayes, neural networks | k-nearest neighbors |
| **Training** | Slow-ish | Instant |
| **Prediction** | Fast | Slow (compares against all stored records) |

---

## Quick Reference

| Task | Target | Supervised? | Example |
|------|--------|-------------|---------|
| Classification | Category | Yes | Spam vs. not spam |
| Regression | Number | Yes | House price |
| Clustering | None | No | Customer segments |
| Association | None | No | Items bought together |
| Anomaly detection | None (usually) | Usually no | Fraudulent transactions |

## Common Mistakes

- Using regression for a yes/no target because the classes were coded as 0 and 1. That's still classification (see logistic regression in [09-05](09-05-logistic-regression.md)).
- Treating clustering output as "the truth". Clusters depend on the attributes and the similarity measure you chose.
- Confusing **classification** (assign to known classes) with **clustering** (discover unknown groups).
- Forgetting that anomaly detection usually lacks labels: you rarely have a complete list of past frauds.

---

> **Exercises:** [01 · Foundations exercises](../02-exercises/01-foundations-exe.md)
>
> **Quiz:** [Module 01 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=01)

---

⬅️ Previous: [01-01: What Is Data Mining?](01-01-what-is-data-mining.md)  
➡️ Next: [01-03: The Data Mining Process & Ethics](01-03-process-and-ethics.md)
