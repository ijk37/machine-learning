# 📏 Project 03: Similarity Search

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_03-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 03">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Module:** 04 Similarity & Distance · **Difficulty:** ⭐⭐ · **Time:** 2–3 hours

---

## 🎯 Objective

Build a nearest-neighbor search engine whose proximity measure you can swap, then run it on three kinds of data: dense numbers (music tracks), sets (shopping baskets), and text (product reviews). You'll measure, not just assert, how much the right measure and the right scaling matter, using a simple score: do a record's nearest neighbors belong to the same group?

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Minkowski family | Manhattan (L1), Euclidean (L2), supremum (L∞): larger r lets the biggest difference dominate |
| Scaling | without it, the attribute with the largest numeric spread decides every distance |
| SMC versus Jaccard | SMC counts shared zeros as agreement; Jaccard ignores them |
| Cosine | the angle between vectors, ignoring their length: the standard for text |
| Correlation | cosine after centering: compares patterns, not magnitudes |
| Gower | per-attribute similarities on a 0–1 scale, averaged: for mixed types |
| precision@k | the share of a query's k nearest neighbors that belong to its group |

Read first: [04-01 Distance Measures](../../01-notes/04-01-distance-measures.md), [04-02 Similarity Measures](../../01-notes/04-02-similarity-measures.md), and [04-03 Choosing a Proximity Measure](../../01-notes/04-03-choosing-a-proximity-measure.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates the three datasets below (seed 37) |
| `tracks.csv` | 42 invented tracks in 6 genres: tempo, energy, danceability, acousticness, duration |
| `baskets.csv` | 36 invented shopping baskets over a 40-product catalog; 6 are "light shoppers" with 1–2 items |
| `reviews.txt` | 18 short product reviews, including a one-word review and one review written twice |
| `similarity.py` | every measure, the search engine, and the evaluation; `selftest` checks each measure against the notes |

## 🧩 Tasks

### Part A: Numbers and scaling

1. Run `python similarity.py selftest`. Every value should match a worked example in the notes.
2. Run `python similarity.py tracks --query T01 --raw`, then without `--raw`. The raw search says a rock track is T01's closest match. Which two attributes decided that, and why?
3. Run `python similarity.py evaluate`. By how much does standardizing improve precision@5? Compare the four measures on z-scores: is the difference between them as large as the difference scaling makes?
4. Pick two other queries of your own and repeat step 2 with `--measure manhattan` and `--measure supremum`. Does supremum ever disagree with Euclidean on the top neighbor? Why might it?

### Part B: Sets and text

1. Run `python similarity.py baskets`. SMC's three best matches for C02 are light shoppers who barely overlap with C02. Compute SMC for C02 and C06 by hand (C06 shares no items with C02) and explain the 0.850.
2. When would SMC be the **right** choice? Give an example of binary data where shared zeros carry real information.
3. Run `python similarity.py docs`. Why does Euclidean distance rank the one-word review "battery" first?
4. Now run `python similarity.py docs --query "screen flickers"`. Euclidean ties an unrelated review about batteries with the correct answer. Explain the tie with a two-line calculation.

### Part C: Write-up questions

- Run `python similarity.py pattern`. A fraud analyst wants customers whose spending **trend** resembles a known fraud case; a marketing analyst wants customers who spend **similar amounts**. Which measure does each need?
- Cosine on z-scored tracks scored best in `evaluate`. Why can cosine work on dense numeric data once it's centered, and what would it miss on raw (uncentered) numbers?
- Every measure in this project treats all attributes as equally important. Propose one way to learn attribute weights from the genre labels.

## ▶️ Expected output (`python similarity.py demo`)

```text
== Tracks: the same query, unscaled and scaled ==
query: T01  Silver Static      Folk     tempo 119  energy 0.43  dance 0.40  acoustic 0.64  202s
5 nearest by euclidean on raw numbers:
   T02  Broken Postcards   Rock     tempo 120  energy 0.92  dance 0.37  acoustic 0.03  204s   d=2.369
   T22  Glass Avenue       Pop      tempo 115  energy 0.47  dance 0.71  acoustic 0.16  203s   d=4.163
   T06  Quiet Gardens      Rock     tempo 131  energy 0.83  dance 0.51  acoustic 0.14  198s   d=12.666
   T24  Winter Thunder     Pop      tempo 116  energy 0.67  dance 0.72  acoustic 0.20  215s   d=13.355
   T19  Lucky Thunder      Pop      tempo 101  energy 0.84  dance 0.67  acoustic 0.15  206s   d=18.452
   same genre as the query: 0 of 5

query: T01  Silver Static      Folk     tempo 119  energy 0.43  dance 0.40  acoustic 0.64  202s
5 nearest by euclidean on z-scores:
   T21  Broken Echoes      Folk     tempo  98  energy 0.49  dance 0.33  acoustic 0.84  179s   d=1.267 ✓
   T35  Crimson Gardens    Folk     tempo  95  energy 0.41  dance 0.58  acoustic 0.72  239s   d=1.559 ✓
   T08  Lucky Rivers       Folk     tempo 100  energy 0.41  dance 0.45  acoustic 0.88  259s   d=1.560 ✓
   T22  Glass Avenue       Pop      tempo 115  energy 0.47  dance 0.71  acoustic 0.16  203s   d=1.984
   T32  Neon Tides         Folk     tempo  99  energy 0.37  dance 0.43  acoustic 0.93  286s   d=2.024 ✓
   same genre as the query: 4 of 5

== Which measure works best? ==
every track as a query: what share of its 5 nearest neighbors share its genre?
   (genre is never used by the measures; chance level is 6 of 41 = 0.146)
   measure      raw numbers   z-scores
   euclidean          0.314      0.633
   manhattan          0.324      0.605
   supremum           0.338      0.590
   cosine             0.252      0.643
   standard deviation of each raw feature: tempo_bpm 21.79, energy 0.24, danceability 0.22, acousticness 0.35, duration_s 53.26

== Baskets: SMC versus Jaccard ==
query C02 (breakfast, 5-item basket): bread, flour, jam, milk, orange juice
catalog: 40 products, so most positions are shared zeros
top 3 by SMC:
   C12  light       1-item basket, 1 shared   SMC = 0.900
   C36  light       1-item basket, 1 shared   SMC = 0.900
   C06  light       1-item basket, 0 shared   SMC = 0.850
top 3 by Jaccard:
   C07  breakfast   7-item basket, 3 shared   Jaccard = 0.333
   C22  breakfast   7-item basket, 3 shared   Jaccard = 0.333
   C27  breakfast   7-item basket, 3 shared   Jaccard = 0.333
average similarity to the 6 light shoppers (1–2 items): SMC 0.858, Jaccard 0.067
every regular shopper as a query (30): share of the top 3 with the same shopper type
   SMC      0.678
   Jaccard  0.978
   cosine   0.944

== Reviews: cosine versus Euclidean ==
query: "my battery drains quickly"  →  terms ['battery', 'drains', 'quickly']
vocabulary: 53 terms after removing stopwords
top 3 by cosine:
   R02  0.816  the battery drains quickly and battery life is poor
   R16  0.577  battery
   R01  0.408  battery life is great and the battery charges fast
top 3 by euclidean:
   R16  1.414  battery
   R02  1.732  the battery drains quickly and battery life is poor
   R12  2.449  charger stopped working and the battery will not charge
R18 is R01 written twice: cosine(R01, R18) = 1.000, Euclidean = 2.828

== Pattern versus magnitude ==
monthly spending ($):    Jan    Feb    Mar    Apr    May    Jun
   A                     100    120    140    160    180    200
   B = 10 × A           1000   1200   1400   1600   1800   2000
   C                     160    140    170    150    160    140
   Euclidean(A, B) = 3,391.5   correlation(A, B) = +1.000
   Euclidean(A, C) = 94.9     correlation(A, C) = -0.265
   Euclidean: A is like C (similar amounts).  Correlation: A is like B (the same trend).
```

## ✅ Checkpoints

- [ ] `selftest` passes (L2 = 5.385, SMC = 0.70, Jaccard = 0.40, cosine = 0.843, r = 0.77, Gower = 0.60)
- [ ] Standardizing raises precision@5 from about 0.3 to about 0.6 for every measure
- [ ] You can explain why SMC prefers 1-item baskets and Jaccard doesn't
- [ ] You can explain why Euclidean favors short documents and cosine doesn't

## 📦 Deliverables

1. Your answers to Parts A–C, each supported by numbers from your runs.
2. The two extra track queries from Part A step 4, with a sentence on what each shows.

## 🚀 Extensions

- Add **weighted Euclidean distance** and search for weights (for example, a grid over 0, 0.5, 1, 2 per attribute) that maximize precision@5. Is the improvement real, or are you overfitting 42 tracks?
- Add simple **stemming** (strip "s", "es", "er", "ing") so that "charge", "charges", and "charger" match. Which review queries improve?
- Replace term counts with **TF-IDF** weights and rerun the review searches. Which word stops dominating?
- Implement a **Gower search** over the tracks that also uses genre, and explain why precision@5 is no longer a fair score for it.

---

<div align="center" markdown>

[← 02 · Preprocessing Toolkit](../02-preprocessing-toolkit/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 04 · Rule Learner →](../04-rule-learner/README.md)

</div>
