# 📨 Project 06: Naive Bayes Spam Filter

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_06-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 06">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Module:** 07 Bayes & Nearest Neighbors · **Difficulty:** ⭐⭐ · **Time:** 2–3 hours

---

## 🎯 Objective

Build a multinomial Naive Bayes spam filter from word counts, then take it apart: see which words carry the evidence, explain any single verdict as a sum of word contributions, trade precision for recall with a threshold, and find out what goes wrong without smoothing or without logarithms.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Multinomial Naive Bayes | `P(c | message) ∝ P(c) × Π P(w | c)` over the message's words |
| Word likelihood | `P(w | c) = (count(w, c) + α) / (words in c + α × |V|)` |
| Laplace smoothing | α = 1: no word ever gets probability zero |
| Log-odds | `ln P(spam)/P(ham) + Σ ln P(w | spam)/P(w | ham)`; positive means spam |
| Underflow | a product of hundreds of small numbers is rounded to 0.0, so add logs instead |
| Threshold | flag a message only when P(spam) exceeds t; higher t trades recall for precision |

Read first: [07-01 Bayes' Theorem](../../01-notes/07-01-bayes-theorem.md) and [07-02 Naive Bayes](../../01-notes/07-02-naive-bayes.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates `messages.csv` from templates, with hard cases and texting noise (seed 37) |
| `messages.csv` | 600 invented text messages: 220 spam, 380 ham |
| `spam.py` | the classifier and every experiment; `selftest` checks the arithmetic against hand calculations |

## 🧩 Tasks

### Part A: Train and inspect

1. Run `python spam.py selftest`. Then compute P(spam | "free lunch") for the four-message corpus in `selftest()` by hand, and check that you get 0.5535.
2. Run `python spam.py evaluate`. All three mistakes are the same kind of message. What are they, and why do their words look like spam to the model?
3. Run `python spam.py words`. "free" and "call" come out slightly **ham**-like. Explain why, using their counts. What does that tell you about building spam filters from intuition?

### Part B: Explaining and thresholding

1. Run `python spam.py explain "hi mum my phone broke this is my new number"`. This is a classic scam. Which words convicted it? Would a filter with only "obvious" spam words (prize, claim, cash) catch it?
2. Explain one of the three misclassified ham messages from Part A word by word. Which single word moves the log-odds most?
3. Run `python spam.py threshold`. A spam filter that hides a real message is worse than one that lets a spam through. Which threshold would you deploy, and what does it cost in missed spam?

### Part C: Smoothing, underflow, and write-up

1. Run `python spam.py smoothing`. With α = 0, accuracy is still 97.8%, yet 176 of 180 decisions are made by a **veto**. Why is that a problem even when accuracy looks fine? (Think about the probabilities the model reports and the threshold table.)
2. Why does accuracy fall when α grows to 20? What is heavy smoothing doing to the word likelihoods?
3. Run `python spam.py underflow`. The product of probabilities is printed as 0.0. Show with one line of algebra why comparing log scores picks the same class as comparing the products would.
4. The naive assumption treats "gift" and "card" as independent evidence. Is that reasonable? What effect does it have on the reported probabilities?

## ▶️ Expected output (`python spam.py demo`)

```text
== Evaluation ==
training: 420 messages (154 spam, 266 ham); vocabulary 222 words
priors: P(spam) = 0.367, P(ham) = 0.633; words seen: spam 1735, ham 2240

test set: 180 messages
                 predicted spam   predicted ham
   actual spam               66               0
   actual ham                 3             111
   accuracy 98.3%   precision 95.7%   recall 100.0%   F1 0.978
   misclassified:
   M197 (ham, P(spam) = 0.862)  can you send me your new number
   M123 (ham, P(spam) = 0.922)  can you send your new number
   M378 (ham, P(spam) = 0.876)  can you me your new number thx

== Which words matter ==
log-likelihood ratio  ln P(w | spam) / P(w | ham)  (positive = evidence for spam)
   most spam-like: today +4.01, this +3.99, claim +3.97, prize +3.76, click +3.76, cash +3.53, account +3.32, no +3.17
   most ham-like:  at -3.99, table -3.10, will -3.10, office -3.03, meeting -2.86, tonight -2.81, tuesday -2.81, when -2.81
   'free': spam count 13, ham count 28, ratio -0.50
   'call': spam count 12, ham count 34, ratio -0.76
   'won': spam count 24, ham count 21, ratio +0.36
   'now': spam count 34, ham count 13, ratio +1.15

== Explaining one verdict ==
message: "urgent claim your free gift card now"
   start (prior odds)     -0.55
   urgent                 +0.92   running total +0.38
   claim                  +3.97   running total +4.34
   your                   +0.86   running total +5.20
   free                   -0.50   running total +4.70
   gift                     skipped (not in the training vocabulary)
   card                   +2.31   running total +7.01
   now                    +1.15   running total +8.15
   log-odds +8.15  →  P(spam) = 1.000  →  SPAM

== Explaining a hard case ==
message: "are you free for dinner i won a gift card at the quiz"
   start (prior odds)     -0.55
   are                    -2.54   running total -3.09
   you                    -0.14   running total -3.23
   free                   -0.50   running total -3.73
   for                    -0.43   running total -4.16
   dinner                 -1.85   running total -6.01
   i                      -0.66   running total -6.67
   won                    +0.36   running total -6.31
   a                      +1.28   running total -5.03
   gift                     skipped (not in the training vocabulary)
   card                   +2.31   running total -2.72
   at                     -3.99   running total -6.71
   the                    -1.94   running total -8.65
   quiz                   -1.97   running total -10.61
   log-odds -10.61  →  P(spam) = 0.000  →  ham

== Thresholds ==
raising the threshold: flag a message only when P(spam) is above it
   threshold  precision  recall  ham wrongly flagged  spam missed
   0.5            95.7%  100.0%                    3            0
   0.9            98.5%  100.0%                    1            0
   0.99          100.0%   97.0%                    0            2
   0.999         100.0%   90.9%                    0            6
   0.9999        100.0%   81.8%                    0           12

== Smoothing ==
smoothing: P(w | c) = (count(w, c) + α) / (words in c + α × |V|)
   α       accuracy  precision  recall   decided by a veto   both classes vetoed
   0          97.8%      95.6%   98.5%                 176                     1
   0.01       98.3%      95.7%  100.0%                   0                     0
   0.1        98.3%      95.7%  100.0%                   0                     0
   1          98.3%      95.7%  100.0%                   0                     0
   5          97.8%      95.6%   98.5%                   0                     0
   20         95.6%      95.3%   92.4%                   0                     0
   (a veto: some word never appeared in one class's training messages, so that class scores −∞)
   with α = 0, "are you free for pizza tonight i won a gift card":
   log scores spam -inf, ham -inf; spam is vetoed by are, pizza, tonight and ham by card

== Underflow ==
a long document of 1254 words, scored for the ham class:
   multiplying probabilities: 0.0  (underflow: too small for a float)
   adding logarithms:         -5760.4  (fine, and the comparison between classes still works)
   smallest positive float is about 5e-324, that is 10^-323; this product is 10^-2502
```

## ✅ Checkpoints

- [ ] `selftest` passes (P(spam | word) = 0.893; P(spam | 'free lunch') = 0.5535)
- [ ] Test accuracy is 98.3%, with 3 ham messages flagged as spam and no spam missed
- [ ] You can explain any verdict as a prior plus a sum of word contributions
- [ ] You can explain why α = 0 produces vetoes and why α = 20 blurs the evidence

## 📦 Deliverables

1. Your answers to Parts A–C, with the explanations you ran.
2. A recommended threshold for deployment, with one paragraph justifying it from the threshold table.

## 🚀 Extensions

- Implement the **Bernoulli** variant (each word present or absent, and absent words count as evidence too). Compare its accuracy and its explanation of the scam text.
- Add **bigrams** ("new number", "gift card") as extra tokens. Do the three ham mistakes get fixed?
- Choose α by **5-fold cross-validation** on the training messages instead of looking at the test set.
- Train and test the filter on a public SMS spam collection (the UCI repository has one). Which preprocessing steps start to matter on real messages?

---

<div align="center" markdown>

[← 05 · Decision Tree from Scratch](../05-decision-tree-from-scratch/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 07 · k-NN & Choosing k →](../07-knn-and-choosing-k/README.md)

</div>
