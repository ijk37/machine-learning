# 03-04: Dimensionality Reduction & Feature Selection

More attributes sound like more information, but past a point they make learning harder: data spreads thin, distances stop meaning much, models overfit, and everything runs slower. This lesson explains the **curse of dimensionality** and the two ways to fight it: **feature selection** (keep the best of the original attributes) and **dimensionality reduction** (build a few new attributes that capture most of the information), plus **feature creation**, which goes the other way.

---

## The Curse of Dimensionality

As the number of attributes grows, the data becomes increasingly **sparse** in the space it occupies.

```text
Cover each attribute's range with 10 bins:
  1 attribute   →        10 cells
  2 attributes  →       100 cells
  3 attributes  →     1,000 cells
 10 attributes  → 10,000,000,000 cells   ← 1,000 records leave almost every cell empty
```

Consequences:

| Effect | Why it hurts |
|--------|--------------|
| **Distances concentrate** | In high dimensions, the nearest and farthest neighbors of a point are almost the same distance away, so "nearest" carries little meaning. k-NN and clustering suffer most. |
| **Overfitting** | With many attributes and few records, some attribute will separate the training classes perfectly by chance. |
| **Cost** | Time and memory grow with every attribute. |
| **Interpretability** | Nobody can inspect a model with 5,000 inputs. |

---

## Feature Subset Selection

Keep a **subset** of the original attributes and drop the rest. Two kinds of attributes are worth dropping:

- **Redundant** attributes duplicate information in others. Example: price including tax and price excluding tax; age and year of birth.
- **Irrelevant** attributes carry no information about the target. Example: student ID when predicting exam grades.

### Three approaches

| Approach | How it works | Pros | Cons |
|----------|--------------|------|------|
| **Filter** | Score each attribute independently of any model (correlation with the target, information gain, chi-square), keep the top ones | Fast; model-independent | Misses attributes that only help in combination; may keep redundant pairs |
| **Wrapper** | Use the learning algorithm itself as a black box: try subsets, keep the one with the best validated accuracy (e.g., forward selection, backward elimination) | Finds subsets that work for *this* model | Slow: many models trained; risk of overfitting the selection |
| **Embedded** | Selection happens inside training | Efficient | Tied to one algorithm |

Embedded examples: a decision tree only uses the attributes it splits on ([06-04](06-04-trees-in-practice.md)); L1-regularized regression drives some weights to exactly zero.

```text
Forward selection (a wrapper):
  start with {}
  repeat: try adding each remaining attribute; keep the one that improves validated accuracy most
  stop when no addition helps
```

> [!WARNING]
> Choose features using **training data only**. Selecting the attributes that look best on the whole dataset, then cross-validating, leaks information and inflates accuracy.

---

## Dimensionality Reduction: Principal Component Analysis

Instead of picking original attributes, **PCA** builds **new** attributes (principal components) as linear combinations of the old ones:

1. The first component is the direction of **greatest variance** in the data.
2. Each later component is the direction of greatest remaining variance, **perpendicular** to all earlier ones.
3. Keep the first few components that together explain most of the variance; drop the rest.

```text
   y │          ●   ●             PC1: along the cloud (most of the spread)
     │      ●  ●  ●               PC2: across it (little spread) → drop it
     │   ●  ●  ●
     │ ●  ●
     └────────────── x            2 attributes → 1 component, little information lost
```

**Worked example:** five points with `x = 1, 2, 3, 4, 5` and `y = 2, 4, 5, 4, 5`.

```text
Variances: var(x) = 2.5, var(y) = 1.5, covariance(x, y) = 1.5
Eigenvalues of the covariance matrix: 3.58 and 0.42  (total 4.0)
PC1 direction ≈ (0.81, 0.58), explains 3.58 / 4.0 ≈ 89.5% of the variance
→ one component keeps almost 90% of the information in two attributes
```

Properties of PCA:

- **Unsupervised:** it ignores the class labels, so the highest-variance direction isn't guaranteed to be the most useful for classification.
- **Scale-sensitive:** standardize first ([03-03](03-03-normalization-and-transformation.md)), or the attribute with the largest units dominates PC1.
- **Less interpretable:** a component like `0.81·income + 0.58·age` has no plain-language name.
- Also removes noise (the small components are often mostly noise) and makes data easier to visualize in 2-D or 3-D.

---

## Feature Creation

Sometimes the best attributes aren't in the raw data, and you construct them.

| Method | Example |
|--------|---------|
| **Feature extraction** | From raw images: edges, textures, color histograms. From text: word counts. From a time series: mean, peak, trend |
| **Combining attributes** | Density = mass ÷ volume; body-mass index from weight and height; debt-to-income ratio |
| **Mapping to a new space** | A periodic signal is clearer as frequencies (Fourier transform) than as raw samples |
| **Domain knowledge** | "Days since last purchase" from a list of purchase dates |

A single well-chosen feature can beat a more powerful algorithm. Deep learning ([10-04](10-04-deep-learning.md)) is notable because it **learns** features from raw data instead of relying on people to design them.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Curse of dimensionality | Data grows sparse and distances lose meaning as attributes increase |
| Redundant attribute | Duplicates information already in other attributes |
| Irrelevant attribute | Carries no information about the target |
| Filter method | Score attributes without a model |
| Wrapper method | Search subsets using the model's validated accuracy |
| Embedded method | Selection happens inside training (trees, L1) |
| PCA | New perpendicular axes ordered by variance; keep the top few |
| Feature creation | Build new attributes from existing ones |

## Common Mistakes

- Running PCA without standardizing, so the largest-unit attribute becomes PC1.
- Assuming the top principal components are the best for classification; PCA never looks at the labels.
- Selecting features on the full dataset before cross-validating.
- Keeping an ID column because it "might help". It lets a model memorize records.
- Expecting more attributes to always help; with few records they often hurt.

---

> **Exercises:** [03 · Data Preprocessing exercises](../02-exercises/03-preprocessing-exe.md)
>
> **Quiz:** [Module 03 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=03)

---

⬅️ Previous: [03-03: Normalization & Transformation](03-03-normalization-and-transformation.md)  
➡️ Next: [04-01: Distance Measures](04-01-distance-measures.md)
