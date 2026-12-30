# 01-01: What Is Data Mining?

Every card swipe, sensor reading, click, and lab result ends up stored somewhere. Storage is cheap and collection is automatic, so most organizations now hold far more data than anyone can read. **Data mining** is the set of methods for turning that pile of records into patterns you can act on, and **machine learning** supplies most of the algorithms that do the work. This lesson defines both terms, shows where they came from, and explains why a "pattern" alone is not enough.

---

## Why Now? The Data Explosion

Two forces created the field.

| Force | What changed | Examples |
|-------|--------------|----------|
| **Commercial** | Every transaction is logged, and competitors use the data to personalize and optimize | Retail purchase histories, web clickstreams, bank and card transactions, social-network activity |
| **Scientific** | Instruments now produce data faster than scientists can inspect it | Satellite remote sensing, sky surveys, gene-expression arrays, brain imaging, climate simulations |

Behind both is the same mantra: *collect whatever you can, whenever you can, because it may be valuable later*, either for the purpose it was gathered for or for a purpose nobody planned. Hardware also became cheap and fast enough to search millions of records in minutes.

> [!NOTE]
> "More data" doesn't automatically mean "more knowledge". Raw data is usually noisy, incomplete, and collected for some other reason. Most of the effort in a real project goes into preparing the data (Modules [02](02-03-data-quality.md) and [03](03-01-aggregation-and-sampling.md)), not into the algorithm.

---

## Three Working Definitions

No single definition is official. These three capture the idea from different angles:

1. **Finding patterns** in data that give insight or support fast, accurate decisions.
2. The **non-trivial extraction** of implicit, previously unknown, and potentially useful information from data.
3. The **exploration and analysis**, by automatic or semi-automatic means, of large quantities of data to discover meaningful patterns.

The key words are *non-trivial*, *previously unknown*, and *useful*. Looking up a customer's phone number is a query, not data mining. Discovering that customers who buy a certain set of items are likely to cancel their subscription next month *is* data mining.

```text
   What is NOT data mining              What IS data mining
   ───────────────────────              ───────────────────
   Look up a record by its ID           Group customers by buying behavior
   Sort sales by region                 Predict which loans will default
   Count yesterday's web visits         Flag card transactions that look like fraud
   Search the web for "pizza"           Learn which words signal a spam email
```

---

## Where the Ideas Come From

Data mining sits where four older fields meet:

```text
              Statistics
                  │
  Machine  ───  DATA  ───  Pattern
  learning / AI  MINING    recognition
                  │
           Database systems
```

| Field | What it contributes |
|-------|---------------------|
| **Statistics** | Sampling, estimation, hypothesis testing, the language of uncertainty |
| **Machine learning / AI** | Algorithms that learn a model from examples |
| **Pattern recognition** | Classifying signals and images; distance-based methods |
| **Database systems** | Efficient storage, indexing, and querying of huge datasets; parallel and distributed computing |

Data mining is also a core part of **data science**: the broader practice of collecting, cleaning, analyzing, and communicating with data.

### Machine learning vs. statistics

Historically the two fields asked different questions:

- **Statistics** started from a hypothesis and *tested* it ("Is this drug better than the placebo?").
- **Machine learning** *searched* a space of possible hypotheses for the one that best fits the data ("Which combination of symptoms best predicts the diagnosis?").

The overlap was always large. Decision trees (CART and C4.5) and nearest-neighbor methods were developed independently in both communities, and today nearly every learning algorithm uses statistical ideas. Treat them as two accents of the same language.

---

## Machine Learning in One Picture

A machine learning algorithm takes **examples** and produces a **model**: a function that maps inputs to an output.

```text
     training examples              learning                 model
  ┌────────────────────────┐        algorithm          ┌───────────────┐
  │ x₁  x₂  x₃ ... │   y   │  ───►  (tree, rules,  ───►│   ŷ = f(x)    │
  │ attributes     │ label │         Naive Bayes,      └───────┬───────┘
  └────────────────────────┘         network, ...)             │
                                                  new record x ──► prediction ŷ
```

- The **attributes** (features) `x` describe each record.
- The **label** `y` is what you want to predict (when it is known).
- The **model** has parameters that the algorithm sets from the data. A linear model `ŷ = w₀ + w₁x` has two; a deep network can have billions.

The goal is never to describe the training examples perfectly. It is to **generalize**: make good predictions on records the model has never seen. [Module 08](08-01-confusion-matrix-and-metrics.md) is entirely about measuring that.

### A model you can build by hand

Suppose you want to predict which customers will cancel, using one attribute: how many times each contacted support last month.

| Customer | Support contacts `x` | Cancelled? `y` |
|----------|----------------------|----------------|
| A | 0 | no |
| B | 1 | no |
| C | 1 | no |
| D | 3 | yes |
| E | 4 | yes |
| F | 5 | yes |

Pick a simple form for the model, *IF contacts > θ THEN yes ELSE no*, and let the data choose the parameter `θ`. Every customer who stayed has at most 1 contact and every customer who cancelled has at least 3, so the midpoint is a sensible cutoff:

```text
θ = (1 + 3) / 2 = 2          model:  IF contacts > 2 THEN yes ELSE no

Training records:  A ✓  B ✓  C ✓  D ✓  E ✓  F ✓      6 of 6 correct
```

Now try it on four customers it has never seen:

| New customer | Contacts | Model says | What happened | Correct? |
|--------------|----------|------------|---------------|----------|
| G | 0 | no | no | ✓ |
| H | 1 | no | no | ✓ |
| I | 2 | no | yes | ✗ |
| J | 6 | yes | yes | ✓ |

The model scored 100% on the records it learned from and 75% on new ones. The second number is the honest one, though four records are far too few to trust it. Every algorithm in this course follows the same steps: choose a form, fit its parameters to examples, and check it on new records.

---

## Why Patterns Can Mislead

Strong, accurate patterns are what you need for decisions, and three problems stand in the way:

| Problem | What it means | Example |
|---------|---------------|---------|
| **Most patterns are not interesting** | Many patterns are obvious or useless | "Pregnant patients are female" is 100% accurate and tells you nothing |
| **Patterns may be spurious** | Search enough combinations and some will look strong by chance | A stock-picking rule that worked perfectly on last year's data and fails this year |
| **Data may be garbled or missing** | Errors in the data become errors in the pattern | A sensor that reports 0 when it fails makes "0" look like a real value |

The second problem is the most dangerous. When an algorithm tries thousands of candidate patterns, a few will fit the sample well purely by luck.

You can work out how easily this happens. Take 1,000 stock-picking "rules" that are really coin flips, and test each one on 10 days of up-or-down moves:

```text
P(one rule gets all 10 days right)       = (1/2)^10            = 1/1024 ≈ 0.001
Expected number of perfect rules         = 1000 × 1/1024       ≈ 0.98
P(at least one rule looks perfect)       = 1 − (1023/1024)^1000 ≈ 0.62
```

So there's about a 62% chance that a worthless rule shows a perfect record. If you only see the winner, it looks like skill. The defense is to test it on data that played no part in finding it.

[08-04](08-04-overfitting-and-model-selection.md) calls this the **multiple comparison** problem, and it's one of the main causes of overfitting.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Data mining | Non-trivial discovery of useful, previously unknown patterns in large data |
| Machine learning | Algorithms that learn a model from examples |
| Model | A function `ŷ = f(x)` whose parameters are learned from data |
| Attribute (feature) | A property that describes each record |
| Label (class, target) | The value a predictive model tries to output |
| Generalization | Performing well on new, unseen records |
| Spurious pattern | A pattern that fits the sample by chance and won't hold on new data |

## Common Mistakes

- Calling any database query or report "data mining". Retrieval of known facts isn't discovery.
- Judging a model by how well it fits the training data instead of how well it generalizes.
- Assuming more data fixes everything. Biased or garbled data at scale produces biased, garbled patterns at scale.
- Treating machine learning and statistics as rivals. Most algorithms in this course have a statistical interpretation.

---

## Check Yourself

Answer each one before opening it.

<details markdown>
<summary>A dashboard shows average sales per region. Is that data mining?</summary>

No. It summarizes facts you already have. Discovering a non-obvious group of regions that respond to the same promotion would be.

</details>

<details markdown>
<summary>In the support-contacts example, what are the attribute, the label, and the parameter?</summary>

The attribute is the number of support contacts, the label is whether the customer cancelled, and the parameter is the cutoff `θ = 2`, which was set from the data.

</details>

<details markdown>
<summary>A model is 100% correct on its training data. What do you know about how it will do on new data?</summary>

Very little. It may have found a real pattern or fitted the quirks of that sample. You need records it hasn't seen to tell the difference.

</details>

<details markdown>
<summary>Why does testing more candidate patterns make a "perfect" one less convincing?</summary>

Each extra candidate is another chance for luck to produce a good fit. With 1,000 coin-flip rules and 10 days, a perfect record turns up about 62% of the time.

</details>

---

> **Exercises:** [01 · Foundations exercises](../02-exercises/01-foundations-exe.md)
>
> **Quiz:** [Module 01 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=01)

---

➡️ Next: [01-02: Data Mining Tasks](01-02-data-mining-tasks.md)
