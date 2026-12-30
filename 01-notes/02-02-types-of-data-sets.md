# 02-02: Types of Data Sets

Not all data arrives as a neat table. Documents, shopping baskets, molecules, DNA, and sensor streams each have their own structure, and the structure decides how you represent the data and which algorithms make sense. This lesson surveys the common types and the three characteristics that matter most when you mine them.

---

## Three Characteristics That Shape Everything

| Characteristic | Meaning | Why it matters |
|----------------|---------|----------------|
| **Dimensionality** | Number of attributes | High dimensionality makes distances less meaningful and models harder to fit (the *curse of dimensionality*, [03-04](03-04-dimensionality-and-feature-selection.md)) |
| **Sparsity** | Most values are zero (or absent) | Store and compute only the non-zeros; use measures that ignore shared zeros |
| **Resolution** | The scale at which data is recorded | Patterns visible at one resolution vanish at another (hourly vs. yearly weather) |

---

## 1. Record Data

The most common type: a collection of records, each with the same fixed set of attributes.

### Data matrix

When every attribute is numeric, each record is a point in an *n*-dimensional space and the whole dataset is an *m × n* matrix (m records, n attributes).

```text
          Load (kg)  Distance (km)  Fuel (L)  Duration (h)
Trip 1      12.0         210          18.5        2.8
Trip 2       3.5          95           7.1        1.2
Trip 3      20.1         340          31.0        4.6
```

### Document data (term vectors)

Each document becomes a vector with one component per term in the vocabulary; the value is how often the term occurs.

```text
              data  model  learn  error  tree  goal  match  team
Document A      3     2      1      0      1     0     0      0
Document B      0     0      0      0      0     2     3      4
Document C      2     1      3      1      2     0     0      0
```

A real vocabulary has tens of thousands of terms and each document uses only a few hundred, so term vectors are **high-dimensional and sparse**. Two documents should be compared by the words they *share*, not the thousands they both lack, which is why cosine similarity ([04-02](04-02-similarity-measures.md)) is the standard choice.

### Transaction data (market baskets)

Each record is a **set of items**, and records have different lengths.

```text
TID   Items
1     coffee, milk, sugar
2     bread, butter
3     coffee, bread, milk, jam
4     coffee, milk
```

You can convert it to record data with one **asymmetric binary** attribute per item (1 = in the basket). As with documents, the result is sparse.

---

## 2. Graph Data

Sometimes the relationships between objects are the data.

| Kind | Nodes | Edges | Example question |
|------|-------|-------|------------------|
| **Graph of objects** | Web pages | Hyperlinks | Which pages are most authoritative? |
| | People | Friendships | Which communities exist? |
| **Objects that are graphs** | Atoms | Chemical bonds | Which substructures make a molecule toxic? |

```text
   Web graph              A molecule (each object is a graph)
   A ──► B                    H   H
   │  ↖  │                    │   │
   ▼    \▼                H ─ C ─ C ─ O ─ H
   C ──► D                    │   │
                              H   H
```

---

## 3. Ordered Data

Here the **order** of values is part of the meaning.

| Kind | Structure | Example |
|------|-----------|---------|
| **Sequential (temporal)** | Records with time stamps | A customer's purchases over a year |
| **Sequence** | An ordered string of symbols, no time stamps | DNA bases (`GGTTCCGCCTTC...`), words in a sentence |
| **Time series** | A measurement repeated over time | Hourly temperature, a daily stock price, heart-rate monitor output |
| **Spatial / spatio-temporal** | Values tied to locations (and times) | Average monthly temperature on a grid covering the globe |

Ordered data has **autocorrelation**: values close in time or space tend to be similar. That breaks the usual assumption that records are independent, so a random train/test split can leak information from the future into the past.

> [!WARNING]
> For time series, test on data **later** than the training data. Shuffling and splitting at random lets the model "see" tomorrow while learning yesterday.

---

## Choosing a Representation

The same raw data can often be represented several ways. Choose the one that matches your question.

| Raw data | Representation | Good for |
|----------|----------------|----------|
| Store receipts | Transaction sets | Association rules |
| Store receipts | Customer × product count matrix | Clustering customers |
| Emails | Term-frequency vectors | Spam classification with Naive Bayes |
| Emails | Sender → recipient graph | Finding communication communities |
| Sensor log | Raw time series | Anomaly detection |
| Sensor log | Summary features (mean, max, trend per hour) | Classification with standard algorithms |

---

## Quick Reference

| Type | Structure | Typical property |
|------|-----------|------------------|
| Data matrix | m records × n numeric attributes | Points in n-dimensional space |
| Document data | Term-count vectors | High-dimensional, sparse |
| Transaction data | Variable-length item sets | Asymmetric binary when encoded |
| Graph data | Nodes and edges | Relationships carry meaning |
| Sequence / time series | Ordered values | Autocorrelation |
| Spatio-temporal | Values over locations and times | Nearby values are similar |

## Common Mistakes

- Forcing every dataset into a dense table and losing the structure (order, links, sets).
- Storing sparse data densely and running out of memory.
- Splitting time-ordered data at random, so the test set overlaps the training period.
- Comparing documents by raw counts, so that long documents look similar to everything.

---

> **Exercises:** [02 · Data & Data Quality exercises](../02-exercises/02-data-exe.md)
>
> **Quiz:** [Module 02 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=02)

---

⬅️ Previous: [02-01: Attributes & Measurement Scales](02-01-attributes-and-scales.md)  
➡️ Next: [02-03: Data Quality](02-03-data-quality.md)
