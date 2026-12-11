# 🧹 Project 01: Data Quality Profiler

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_01-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 01">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Modules:** 02 Data, 03 Preprocessing · **Difficulty:** ⭐⭐ · **Time:** 2–3 hours

---

## 🎯 Objective

Build a tool that **profiles** a CSV file, finds its quality problems on its own (blanks, placeholders, outliers, inconsistent codes, duplicates), then **cleans** it and re-profiles the result. Along the way you'll see why no outlier test can replace a person who knows the data: the tool can flag an age of 0, but only you can decide it means "not recorded".

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Profiling | for every attribute: type, missing count, distinct values, min/max, distribution |
| Placeholders | values such as 0, 999, or "?" that stand for "unknown"; recode them as missing |
| IQR rule | flag values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR |
| z-score rule | flag values more than 3 standard deviations from the mean |
| Inconsistent codes | the same category spelled several ways: 'North', 'north', 'N' |
| Duplicates | exact copies, and near-copies that differ only in formatting |
| Imputation flags | when you fill a missing value, add a 0/1 column recording that you did |

Read first: [02-03 Data Quality](../../01-notes/02-03-data-quality.md) (its cleaning checklist is this project's plan) and [02-01 Attributes & Scales](../../01-notes/02-01-attributes-and-scales.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates `customers.csv`, a synthetic customer table with planted problems (seed 37) |
| `customers.csv` | 307 invented customer records: your dirty data |
| `profile_data.py` | the profiler and cleaner; the `RULES` table at the top holds the domain knowledge |
| `output/customers_clean.csv` | written by `--clean` (ignored by Git) |

## 🧩 Tasks

### Part A: Profile

1. Run `python profile_data.py customers.csv` and read every section before scrolling on.
2. For each column, write down which problems the profiler found. Which ones did it find **without** any rule from `RULES`?
3. The IQR rule flags ten distinct incomes but the z-score rule flags only two. Which rule is right? Look at how income is distributed (median 53,850, mean about 64,000) and explain what the IQR rule is reacting to.
4. The IQR rule catches the seven ages of 0, but the z-score rule doesn't. Compute the z-score of 0 by hand from the printed mean and standard deviation. What is the age of 250 doing to the standard deviation? (This effect is called **masking**.)

### Part B: Clean

1. Run `python profile_data.py customers.csv --clean` and read the cleaning log line by line. Match each line to a step of the cleaning checklist in [02-03](../../01-notes/02-03-data-quality.md).
2. Open `output/customers_clean.csv`. Find a record with `income_was_missing = 1` and check what was filled in.
3. Change the `RULES` entry for `age` so that 0 is **not** treated as missing. Rerun and describe what happens to the age column's median and to the re-profile.
4. Restore the rule. Then change income imputation from the median to the mean (one line in `clean()`). How much does the filled-in value change, and why?

### Part C: Write-up questions

- The age of 250 is almost certainly a typo for 25. Recoding it as missing throws information away; correcting it to 25 is a guess. Which would you do, and what evidence would change your mind?
- The incomes of 480,000 and 615,000 are kept. Argue for keeping them, then argue for removing them. Which models later in the course would they hurt most?
- Mode imputation gave all 9 blank regions the value North, the most common one. What bias can that introduce, and how does the `region_was_missing` flag help a model avoid it?
- Why is `visits_per_month = 0` kept while `visits_per_month = 999` is removed?

## ▶️ Expected output (`python profile_data.py customers.csv --clean`)

```text
== Profile of customers.csv: 307 rows × 8 columns ==

[customer_id]  identifier · 300 distinct of 307
...
[age]  numeric · 307 values · 0 blank
   min 0   Q1 32   median 41   Q3 49   max 250
   mean 41.0   sd 17.9   IQR fences [6.5, 74.5]
   IQR outliers (2 distinct): 0, 250
   |z| > 3      (1 distinct): 250
   zeros: 7  ← real values, or placeholders for 'not recorded'?

[income]  numeric · 307 values · 25 blank
   min 14,700   Q1 40,525   median 53,850   Q3 72,025   max 615,000
   mean 64,061.0   sd 55,080.6   IQR fences [-6,725, 119,275]
   IQR outliers (10 distinct): 123,600, 123,900, 128,300, 129,900, 148,900, 153,800 …
   |z| > 3      (2 distinct): 480,000, 615,000

[region]  categorical · 307 values · 9 blank · 14 distinct spellings
   'North'          74
   'South'          67
   ...
   ⚠ the same value spelled differently: 'East' / 'east'; 'West' / 'west'; 'North' / 'NORTH' / 'north'; 'South' / 'South ' / 'south'
   ⚠ one-letter codes, probably abbreviations: 'E', 'W', 'N', 'S'

[plan]  categorical · 307 values · 0 blank · 7 distinct spellings
   ...
   ⚠ placeholder text that means 'missing': '?' ×4
   ⚠ the same value spelled differently: 'Standard' / 'standard'; 'Premium' / 'premium'; 'basic' / 'Basic'

[visits_per_month]  numeric · 307 values · 0 blank
   min 0   Q1 3   median 4   Q3 6   max 999
   ...
   sentinel 999 appears 6 times  ← a code for 'unknown', not a measurement
...
[duplicates]
   exact duplicate rows: 4
   near-duplicates (identical once case and spacing are ignored, name excluded): 3
   customer_id values that appear more than once: 7  C0130, C0157, C0163, C0201, C0233, C0236 …

== Cleaning log ==
   text: trimmed stray spaces in 10 cells; fixed 3 names typed in capitals
   plan: 4 placeholder values recoded as missing
   region: standardized 31 inconsistent codes
   plan: standardized 7 inconsistent codes
   age: 8 impossible or placeholder values recoded as missing
   visits_per_month: 6 impossible or placeholder values recoded as missing
   duplicates: removed 7 repeated customer_id rows
   age: imputed 8 missing values with the median 41; added age_was_missing
   income: imputed 24 missing values with the median 53,850; added income_was_missing
   region: imputed 9 missing values with the mode 'North'; added region_was_missing
   plan: imputed 4 missing values with the mode 'Basic'; added plan_was_missing
   visits_per_month: imputed 5 missing values with the median 4; added visits_per_month_was_missing
   wrote output\customers_clean.csv: 300 rows × 13 columns

== Re-profile of the cleaned data ==
   age               min 18   median 41   max 68   blank 0
   income            min 14,700   median 53,850   max 615,000   blank 0
   region            North 91, South 75, East 70, West 64
   plan              Basic 161, Standard 79, Premium 60
   visits_per_month  min 0   median 4   max 10   blank 0
   churned           No 239, Yes 61
   customer_id       300 distinct of 300
```

(`...` marks lines left out here; your run prints them all.)

## ✅ Checkpoints

- [ ] The profile reports 7 zero ages, 6 visits of 999, 4 '?' plans, and 7 repeated customer IDs
- [ ] You can explain why the z-score rule misses the zero ages (masking)
- [ ] The cleaned file has 300 rows, 4 region values, 3 plan values, and no blanks
- [ ] Every cleaning step is traceable to a line in the log and, for imputed values, a `_was_missing` flag

## 📦 Deliverables

1. Your annotated profile from Part A (which problems were found, and by which test).
2. The cleaning log from Part B, with your answers to steps 3 and 4.
3. A one-page write-up answering the Part C questions.

## 🚀 Extensions

- Catch near-duplicate **names** with edit distance: 'Ema Abara' and 'Emma Abara' are probably one person. How do you avoid merging two real people with similar names?
- Replace median imputation for income with the median **within each plan**. Does the filled-in value change much? When is group-wise imputation worth it?
- Run the profiler on a real dataset from the UCI repository (the Adult census data uses '?' for missing values). What did the profiler miss that you only found by reading the documentation?

---

<div align="center" markdown>

[← All Projects](../README.md) &nbsp;|&nbsp; [Next: 02 · Preprocessing Toolkit →](../02-preprocessing-toolkit/README.md)

</div>
