# 05-01: The Classification Task

Classification is the workhorse of data mining: spam filters, fraud alerts, medical screening, credit decisions, and image recognition are all classifiers. This lesson defines the task precisely, lays out the general approach every classifier follows (learn from labeled examples, then apply to new ones), and introduces the families of classifiers covered in Modules 05–07, 09, and 10.

---

## Definition

Given a collection of records, each described by a set of attributes **x** and one special attribute, the **class** y:

> **Classification** is the task of learning a target function `f` that maps each attribute set **x** to one of a set of predefined class labels y.

The function `f` is called the **classification model** (or classifier).

```text
 attribute set x                         class label y
 (Contract, Visits, Age)  ──►  f  ──►    Churn ∈ {Yes, No}
```

Two things make a task classification rather than regression:

- The target y is **categorical** (a fixed, finite set of labels), not a number on a continuum.
- The classes are **known in advance**. (If you're discovering the groups, that's clustering.)

| Task | Attribute set x | Class y |
|------|-----------------|---------|
| Spam filtering | Words and header features of an email | spam / not spam |
| Tumor diagnosis | Cell measurements from a biopsy | malignant / benign |
| Fraud detection | Amount, location, time, merchant, account history | fraud / legitimate |
| Handwritten digits | Pixel intensities | 0, 1, ..., 9 |
| Galaxy morphology | Image features | spiral / elliptical / irregular |

---

## Two Purposes for a Model

| Purpose | Question | What matters |
|---------|----------|--------------|
| **Predictive modeling** | What's the class of this new record? | Accuracy on new data |
| **Descriptive modeling** | What distinguishes the classes? | A model people can read: which attributes matter and how |

A neural network can be an excellent predictive model and a poor descriptive one. A short rule list or a small tree can be both.

---

## The General Approach

Every classifier in this course follows the same two-phase pattern:

```text
                ┌──────────────────┐
 Training set   │    Learning      │                       INDUCTION
 (labeled)  ───►│    algorithm     │───► Model f            (learn the model)
                └──────────────────┘          │
                                              ▼
 Test set   ───────────────────────────► apply f ───► predicted labels      DEDUCTION
 (labels hidden, then compared)                         compare with true labels
                                                        → accuracy, errors (Module 08)
```

1. **Induction (training):** a learning algorithm builds a model from a **training set** of records whose classes are known.
2. **Deduction (testing / applying):** the model assigns classes to records it hasn't seen: first a **test set** (whose true labels you hold back to measure performance), then real new data.

> [!IMPORTANT]
> The training and test sets must be **separate**. A model evaluated on its own training data looks far better than it really is; a model that memorized every training record would score 100% and might be useless on anything new. Module 08 covers how to split data properly.

### Performance at a glance

The simplest performance measure counts correct predictions:

```text
accuracy   = correct predictions / total predictions
error rate = wrong predictions   / total predictions  = 1 − accuracy
```

Accuracy has serious blind spots (especially when one class is rare), so Module 08 replaces it with a fuller set of measures built on the **confusion matrix**.

---

## Families of Classifiers

| Family | Model looks like | Module | Eager / lazy |
|--------|------------------|--------|--------------|
| **Rule-based** | IF conditions THEN class | 05 | Eager |
| **Decision tree** | A flowchart of attribute tests | 06 | Eager |
| **Naive Bayes** | Class probabilities from counts | 07 | Eager |
| **k-nearest neighbors** | The stored training records themselves | 07 | **Lazy** |
| **Linear discriminant / logistic regression** | A weighted sum compared with a threshold | 09 | Eager |
| **Neural network** | Layers of weighted sums and activations | 10 | Eager |

The **base rate** belongs in this list too: a trivial classifier that always predicts the most common class (often called **ZeroR**). It learns nothing, and every real model must beat it. If 80% of customers don't churn, a model with 80% accuracy hasn't learned anything yet.

---

## Binary, Multiclass, and the Decision Boundary

- **Binary** classification has two classes (often called positive and negative).
- **Multiclass** has more than two. Some algorithms handle this natively (trees, Naive Bayes, k-NN); others combine binary models (one-vs-rest).

Every classifier divides the attribute space into regions, one per class. The border between regions is the **decision boundary**, and its shape is a good way to compare algorithms:

```text
 Decision tree: axis-parallel     Linear model: one straight     k-NN / neural net: any shape
 rectangles                       line (hyperplane)
  ┌──────┬───────┐                 ┌───────────────┐              ┌───────────────┐
  │ + +  │  − −  │                 │ + +    ╱ − −  │              │ + + ╭──╮ − −  │
  │ +  + │ −   − │                 │  + +  ╱  −  − │              │ +  +│  │ −  − │
  ├──────┘   −   │                 │ +   ╱   − −   │              │  +  ╰╮ ╰──╮ − │
  │ + +    − −   │                 │ + ╱   −   −   │              │ + +  ╰────╯ − │
  └──────────────┘                 └───────────────┘              └───────────────┘
```

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Classification | Learn `f(x) → y` where y is one of a set of known classes |
| Training set | Labeled records used to build the model |
| Test set | Labeled records held back to measure performance |
| Induction / deduction | Learning the model / applying it |
| Accuracy | Correct predictions ÷ all predictions |
| ZeroR (base rate) | Always predict the majority class; the baseline to beat |
| Decision boundary | Where the predicted class changes in attribute space |

## Common Mistakes

- Evaluating a classifier on the data it was trained on.
- Calling a task classification when the target is numeric (that's regression), or when the classes aren't known (that's clustering).
- Celebrating accuracy without comparing it to the majority-class baseline.
- Choosing a black-box model when the job requires explaining each decision.

---

> **Exercises:** [05 · Rule-Based Classification exercises](../02-exercises/05-rule-based-exe.md)
>
> **Quiz:** [Module 05 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=05)

---

⬅️ Previous: [04-03: Choosing a Proximity Measure](04-03-choosing-a-proximity-measure.md)  
➡️ Next: [05-02: Rule-Based Classifiers](05-02-rule-based-classifiers.md)
