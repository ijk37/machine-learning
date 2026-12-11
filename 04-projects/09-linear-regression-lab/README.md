# 📈 Project 09: Linear Regression Lab

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_09-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 09">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Module:** 09 Regression & Linear Models · **Difficulty:** ⭐⭐⭐ · **Time:** 3–4 hours

---

## 🎯 Objective

Fit apartment rents three ways (the least-squares formulas, the normal equations, and gradient descent) and check that they agree. Then measure what the notes only assert: how much two outliers move a line, how standardizing turns a crawl into a sprint for gradient descent, how mini-batches trade noise for speed, and how a flexible polynomial memorizes 15 points and fails on the next 100.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Least squares | choose the weights that minimize the sum of squared residuals |
| Simple regression | `w₁ = Sxy / Sxx`, `w₀ = ȳ − w₁x̄` |
| Normal equations | `w = (XᵀX)⁻¹Xᵀy`: every weight at once |
| Gradient descent | `w ← w − γ ∇MSE(w)`; too large a γ diverges, too small crawls |
| Standardizing | gives every input the same scale, so one γ suits every weight |
| Batch / mini-batch / SGD | all records, a few, or one record per update |
| RMSE, MAE, R² | typical error in the target's units, robust typical error, share of variance explained |

Read first: [09-01 Linear Regression](../../01-notes/09-01-linear-regression.md), [09-02 Gradient Descent](../../01-notes/09-02-gradient-descent.md), and [09-03 Evaluating Regression](../../01-notes/09-03-evaluating-regression.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates both datasets (seed 37) |
| `apartments.csv` | 300 invented apartments: size, distance, age, floor, balcony, rent; two are luxury penthouses |
| `energy.csv` | 220 invented days of a building's energy use against outdoor temperature (U-shaped) |
| `regression.py` | the formulas, a Gaussian-elimination solver, gradient descent, and every experiment |

## 🧩 Tasks

### Part A: Fitting

1. Run `python regression.py selftest`. It reproduces Q1, Q2 and Q4 of the [Module 09 exercises](../../02-exercises/09-regression-linear-models-exe.md), and checks that the normal equations give the same line as the formulas.
2. Run `python regression.py simple`. Two penthouses out of 300 apartments change RMSE by about 100 but MAE by only about 19. Explain the difference using how each metric treats a large residual.
3. Why does including the penthouses make the slope **smaller**, even though they have very high rents? (Look at their sizes.)
4. Run `python regression.py multiple`. Compare the learned weights with the true ones printed below them. Which weight is furthest off, and why might that attribute be the hardest to pin down?
5. The mean predictor scores R² = −0.128 on the test set. How can R² be negative?

### Part B: Gradient descent

1. Run `python regression.py gd`. On raw inputs, γ = 0.001 diverges and γ = 0.0001 still hasn't converged after 5,000 epochs. On standardized inputs, γ = 0.1 converges in 21 epochs. Explain both with the "long, narrow valley" picture from [09-02](../../01-notes/09-02-gradient-descent.md).
2. With standardized inputs, γ = 0.5 converges in **2** epochs. For MSE, the curvature of the error bowl along each standardized input is about 2. Why does that make γ = 0.5 nearly a perfect step, and γ = 1 too large?
3. Run `python regression.py sgd`. After one epoch, which method is closest to the optimum? After 20? Why does stochastic gradient descent never quite settle?

### Part C: Overfitting and write-up

1. Run `python regression.py poly`. Training error falls with every extra degree. At which degree does test error bottom out, and how bad is degree 9?
2. Each row is a median over 50 training sets of 15 days. Why use many training sets (and the median) instead of one?
3. Write a short note to a landlord explaining the multiple-regression model: what each weight means in dollars, how far off a typical prediction is, and what the model can't tell them.

## ▶️ Expected output (`python regression.py demo`)

```text
== Simple regression ==
rent ~ size, all 300 apartments:  ŷ = 116.5 + 13.34 × size_m2
   RMSE 345.2   MAE 214.0   R² 0.403   (each extra m² is associated with $13.34 more rent)
   largest residuals: A046 (64 m², $4,125) +3,155; A045 (49 m², $3,651) +2,881; A014 (89 m², $2,019) +715
without the two penthouses:  ŷ = 49.0 + 14.00 × size_m2
   RMSE 241.1   MAE 194.8   R² 0.604
   including the two penthouses changes the slope by -0.66, RMSE by +104.1 and MAE by only +19.3

== Multiple regression ==
all five attributes, normal equations, 199 training / 99 test apartments (penthouses removed):
   ŷ = 415.3 + 14.10·size_m2 − 38.71·distance_km − 5.82·age_years + 18.29·floor + 108.49·balcony
   (the data were generated with 400 + 14·size − 35·distance − 6·age + 20·floor + 120·balcony, noise sd 110)
   training: RMSE 113.2   MAE 88.6   R² 0.916
   test:     RMSE 120.9   MAE 94.4   R² 0.883
   predicting the training mean ($1,093) for everyone: test RMSE 375.9, R² -0.128

== Gradient descent: raw versus standardized ==
gradient descent to within 1% of the least-squares MSE (12,823), at most 5,000 epochs:
   inputs         learning rate   result
   raw            0.001           diverged (MSE blew up by epoch 4)
   raw            0.0001          not converged after 5,000 epochs: MSE 22,867
   raw            1e-05           not converged after 5,000 epochs: MSE 26,337
   raw            1e-06           not converged after 5,000 epochs: MSE 42,836
   standardized   1               diverged (MSE blew up by epoch 46)
   standardized   0.5             converged in 2 epochs
   standardized   0.1             converged in 21 epochs
   standardized   0.01            converged in 231 epochs
   raw sizes reach 160 while balcony is 0 or 1: the error bowl is a long, narrow valley,
   so any rate small enough not to diverge along size crawls along the other directions

== Batch, mini-batch, stochastic ==
training MSE after each epoch (standardized inputs; least-squares optimum 12,823):
   method                         updates/epoch   epoch 1   epoch 2   epoch 5  epoch 10  epoch 20
   batch (all 199)                            1   867,090   560,109   157,027    28,550    13,015
   mini-batch of 16                          13    91,043    18,670    13,007    12,860    12,924
   stochastic (1 at a time)                 199    32,954    13,292    12,969    12,894    12,883
   more, noisier updates per epoch get close sooner; batch takes the steadiest path

== Polynomial degree and overfitting ==
energy use against temperature: 50 training sets of 15 days, each tested on the same 100 days
   degree  median train RMSE  median test RMSE   (# = test RMSE, capped at 60)
        1              12.62             15.14   ###############
        2               6.15              6.63   #######
        3               5.74              7.14   #######
        4               5.44              7.73   ########
        5               5.14              8.25   ########
        6               4.91             12.21   ############
        7               4.44             22.00   ######################
        8               3.83             42.30   ##########################################
        9               3.35             66.31   ############################################################
   best at degree 2 (the data are quadratic plus noise with sd 6): past it, training error keeps falling while test error climbs
```

The demo takes several seconds, most of them spent in the slow raw-input gradient descent runs.

## ✅ Checkpoints

- [ ] `selftest` passes (w₁ = 1.267, w₀ = 2.933, R² = 0.963; one batch step to (1.000, 2.267))
- [ ] Removing the penthouses raises the size slope from 13.34 to 14.00 and cuts RMSE from 345.2 to 241.1
- [ ] The multiple-regression model scores test RMSE 120.9 and R² 0.883
- [ ] Standardized inputs converge in 21 epochs at γ = 0.1; raw inputs don't converge at any rate tried
- [ ] Median test RMSE is lowest at degree 2 (6.63) and passes 60 at degree 9

## 📦 Deliverables

1. Your answers to Parts A–C, with the numbers that support them.
2. The landlord note from Part C (half a page).

## 🚀 Extensions

- Add **ridge regression** (minimize SSE + λ‖w‖², which adds λ to the diagonal of XᵀX) and rerun the polynomial experiment at degree 9 for λ = 0.001, 0.01, 0.1. Which λ rescues it?
- Use **10-fold cross-validation** on the 120-day pool to choose the polynomial degree without touching the test days.
- Fit **rent per m²** instead of rent. Do the other weights become easier to interpret?
- Add a **learning-rate schedule** (γ₀ / (1 + epoch / 10)) to stochastic gradient descent. Does it settle closer to the optimum?

---

<div align="center" markdown>

[← 08 · Evaluation Lab](../08-evaluation-lab/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 10 · Perceptron & Logistic Regression →](../10-perceptron-and-logistic-regression/README.md)

</div>
