# ➗ Project 10: Perceptron & Logistic Regression

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_10-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 10">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Modules:** 09 Regression & Linear Models, 10 Neural Networks · **Difficulty:** ⭐⭐⭐ · **Time:** 3–4 hours

---

## 🎯 Objective

Train two linear classifiers on the same students and watch them behave very differently. The perceptron finds a separating line when one exists, wanders forever when none does, and fails outright on XOR. Logistic regression never "converges" in that sense; it settles on the most likely weights and gives you probabilities. Because the labels were drawn from a known logistic model (the one in the Module 09 exercises), you can check how close the learned weights get to the truth.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Linear discriminant | `y(x) = w₀ + wᵀx`; predict class 1 when `y(x) > 0` |
| Perceptron rule | `w ← w + λ (y − ŷ) x̃`: change the weights only after a mistake |
| Convergence theorem | the perceptron stops if, and only if, the classes are linearly separable |
| Pocket algorithm | keep the weights with the fewest training errors seen so far |
| Logistic regression | `P(y = 1 | x) = σ(w₀ + wᵀx)`, fitted by minimizing cross-entropy |
| Cross-entropy gradient | `Σ (p − y) x̃`: the same shape as the perceptron update, but graded by confidence |
| Odds ratio | `e^wⱼ`: how much one more unit of xⱼ multiplies the odds of class 1 |

Read first: [09-04 Linear Discriminants & the Perceptron](../../01-notes/09-04-linear-discriminants-and-perceptron.md), [09-05 Logistic Regression](../../01-notes/09-05-logistic-regression.md), and [10-01 Neurons & Perceptrons](../../01-notes/10-01-neurons-and-perceptrons.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates `exam.csv` from the logistic model `t = −5 + 0.6·hours + 1.1·tests` (seed 37) |
| `exam.csv` | 400 invented students: hours of study, practice tests, a noisy `passed` label and a noise-free `separable` label |
| `linear_models.py` | the batch and online perceptron, the pocket algorithm, logistic regression, and the experiments |

## 🧩 Tasks

### Part A: The perceptron

1. Run `python linear_models.py selftest`. It replays Q5–Q8 of the [Module 09 exercises](../../02-exercises/09-regression-linear-models-exe.md), including the batch perceptron's path (−1, 1, −1) → (1, 4, 3) → (−1, 5, 2).
2. Run `python linear_models.py separable`. The weights (−110.0, 13.3, 24.0) look nothing like (−5, 0.6, 1.1), yet the boundary is at 4.66 hours against the true 4.67. Why can't you compare perceptron weights directly, and what **can** you compare?
3. The errors per epoch jump around (166, 12, 62, 59, …) before reaching 0. Why doesn't each epoch improve on the last?
4. Run `python linear_models.py noisy`. Explain why the weights after any one epoch are "a lottery", and why the pocket's weights are a more defensible choice even though they aren't always the best on the test set.
5. Run `python linear_models.py xor`. Draw the four XOR points and convince yourself that no line gets all four right. What would fix it? (Project 11 answers this.)

### Part B: Logistic regression

1. Run `python linear_models.py logistic`. The learned hours weight (0.61) is very close to the truth; the tests weight (1.32) is further off. With only 300 students, is that surprising? How could you measure how uncertain each weight is? (Hint: refit on many bootstrap samples.)
2. The learned model scores 80.0% test accuracy; the **true** model scores 81.0%. Why can't any model do much better on this data?
3. Read the calibration table. In which bin do predicted and actual rates disagree most, and how many students is that based on?
4. Run `python linear_models.py map`. Read off the hours needed to reach P = 0.5 with 0, 2 and 4 practice tests. How does the map show that one practice test is "worth" about 2 hours of study? (Compare 1.32 / 0.61.)

### Part C: Write-up

- Compare the perceptron update `(y − ŷ) x̃` with the logistic gradient `(p − y) x̃`. In two or three sentences, explain why logistic regression keeps learning from points it already classifies correctly and the perceptron doesn't.
- A student asks: "if I take one more practice test, how much does my chance of passing go up?" Explain why the answer depends on where the student starts, using the odds ratio and the map.

## ▶️ Expected output (`python linear_models.py demo`)

```text
== The perceptron on separable data ==
perceptron on 300 students whose labels follow −5 + 0.6·hours + 1.1·tests > 0 exactly
   errors per epoch: 166, 12, 62, 59, 6, 10, 17, 28, 7, 1, 8, 60 …
   converged after 30 epochs: no training errors
   weights (-110.0, 13.3, 24.0); with 2 tests the boundary is at 4.66 hours (true boundary 4.67)
   test accuracy 100.0%: a separating line, but not necessarily the true one

== The perceptron on noisy data ==
perceptron on 300 students with realistic (noisy) pass/fail labels, 60 epochs
   training errors per epoch (first 20): 91, 74, 47, 82, 75, 78, 58, 52, 46, 45, 54, 78, 54, 60, 51, 50, 47, 60, 68, 52
   lowest 44, highest 170, last 51: it never settles
   test accuracy of the weights after each of the last 20 epochs: 31.0% to 83.0%, so stopping at an arbitrary epoch is a lottery
   pocket weights (fewest training errors seen, 44): test accuracy 77.0%

== The perceptron on XOR ==
perceptron on XOR: (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0
   errors per epoch: 2, 1, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 …
   after 40 epochs it still gets 2 of 4 wrong: no single line splits XOR
   the best any line can do is 3 of 4 (try it: every line leaves one corner on the wrong side)

== Logistic regression ==
logistic regression, gradient descent on cross-entropy (300 training students)
   cross-entropy by epoch: 1: 0.6303, 10: 0.4281, 100: 0.3451, 1000: 0.3439, 3000: 0.3439
   learned  t = -5.64 + 0.61·hours + 1.32·tests
   true     t = -5.00 + 0.60·hours + 1.10·tests   (the labels were drawn from this)
   odds ratios: each hour × 1.85 (true 1.82); each practice test × 3.76 (true 3.00)
   boundary with 2 tests: 4.87 hours (true 4.67)
   P(pass | 4 h, 1 test) = 0.135 (true model 0.182)
   P(pass | 6 h, 2 tests) = 0.667 (true model 0.690)
   test: accuracy 80.0%, cross-entropy 0.412; the true model itself scores 81.0% and 0.397
   calibration on the test students (predicted P(pass) versus the actual pass rate):
   0.0–0.2:  20 students, mean predicted 0.09, actual 0.20
   0.2–0.4:  13 students, mean predicted 0.31, actual 0.38
   0.4–0.6:  14 students, mean predicted 0.51, actual 0.79
   0.6–0.8:  16 students, mean predicted 0.72, actual 0.75
   0.8–1.0:  37 students, mean predicted 0.95, actual 1.00

== A probability map ==
P(pass) from the learned model: ' ' below 0.1 … '@' above 0.9;  | marks the 0.5 boundary
   5 tests │####%%%%%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
   4 tests │==|||++***#####%%%%%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
   3 tests │...::::----==||++****####%%%%%%%@@@@@@@@@@@@@@@@@@@
   2 tests │       .......::::----==||++****####%%%%%%%@@@@@@@@
   1 tests │                  ......:::::---==|||++****####%%%%
   0 tests │                             ......::::----==|||++*
           └───────────────────────────────────────────────────
            0 h                                           10 h
```

## ✅ Checkpoints

- [ ] `selftest` passes (perceptron path, signed distances 0.4, −0.8, 0; P(pass) 0.182 and 0.690; boundary 4.67 h; mean cross-entropy 1.06)
- [ ] The perceptron separates the noise-free labels in 30 epochs, with a boundary at 4.66 hours
- [ ] On noisy labels its training errors never reach 0 and its late-epoch test accuracy ranges from 31% to 83%
- [ ] Logistic regression learns t = −5.64 + 0.61·hours + 1.32·tests and scores 80.0% on the test students
- [ ] You can explain why XOR defeats every linear classifier

## 📦 Deliverables

1. Your answers to Parts A and B, with the numbers that support them.
2. The Part C write-up (half a page).

## 🚀 Extensions

- Fit logistic regression by **Newton's method** (iteratively reweighted least squares). How many iterations does it need, compared with gradient descent's epochs?
- **Bootstrap** the logistic regression 200 times and report a 95% interval for each weight. Does the interval for the tests weight contain the true 1.1?
- Add an **L2 penalty** λ‖w‖² to the cross-entropy and show how the weights shrink as λ grows.
- Add a **product feature** hours × tests and refit. Does it help, and can you now solve XOR with a single logistic unit by adding x₁·x₂ as an input?

---

<div align="center" markdown>

[← 09 · Linear Regression Lab](../09-linear-regression-lab/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 11 · Neural Network from Scratch →](../11-neural-network-from-scratch/README.md)

</div>
