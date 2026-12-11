# 🕸️ Project 11: Neural Network from Scratch

<div align="center" markdown>

![Machine Learning](../../assets/banner.svg)

[![View the live site — ijk37.com](https://img.shields.io/badge/%F0%9F%A7%A0_View_the_Live_Site-IJK37.COM-9B1B5F?style=for-the-badge&labelColor=3B4BA8)](https://ijk37.com/machine-learning/)

<img src="https://img.shields.io/badge/Project_11-Hands--on_Lab-9B1B5F?style=for-the-badge&labelColor=5E0F3A" alt="Project 11">

[Home](../../index.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Notes](../../01-notes/README.md) &nbsp;|&nbsp; [Exercises](../../02-exercises/README.md) &nbsp;|&nbsp; [Quiz Hub](../../03-quiz/)

</div>

**Type:** Python lab (standard library only) · **Module:** 10 Neural Networks · **Difficulty:** ⭐⭐⭐⭐ · **Time:** 4–5 hours

---

## 🎯 Objective

Build a multilayer perceptron with backpropagation in plain Python, then prove it works twice: against the hand calculations in the exercises, and against numerical derivatives. Then use it to watch what the notes describe. A hidden layer solves XOR. Small networks get stuck, and weights that start equal stay equal. Capacity matters on spirals. A big network memorizes noisy labels unless you stop it early. Sigmoid gradients fade away in deep networks.

## 📚 Background

| Idea | One-line reminder |
|------|-------------------|
| Forward pass | each unit computes `z = b + Σ wᵢaᵢ`, then its activation, layer by layer |
| Output δ | `y − y*` for a sigmoid or softmax output with cross-entropy loss |
| Hidden δ | `(Σ δ_next · weight) · f′(z)`, where f′ = 1 − a² for tanh and a(1 − a) for sigmoid |
| Weight gradient | δ × the input to that weight |
| Gradient check | compare backprop with `(J(w + ε) − J(w − ε)) / 2ε` |
| Initialization | small random values (Xavier for tanh, He for ReLU); weights that start equal never become different |
| Early stopping | keep the weights from the epoch with the lowest validation loss |
| Vanishing gradients | σ′(z) ≤ 0.25, so gradients shrink through every sigmoid layer |

Read first: [10-01 Neurons & Perceptrons](../../01-notes/10-01-neurons-and-perceptrons.md), [10-02 Multilayer Networks & Backpropagation](../../01-notes/10-02-multilayer-networks-and-backprop.md), [10-03 Training Neural Networks](../../01-notes/10-03-training-neural-networks.md), and [10-04 Deep Learning](../../01-notes/10-04-deep-learning.md).

## 📁 Files

| File | Purpose |
|------|---------|
| `make_data.py` | generates both datasets (seed 37) |
| `spiral.csv` | 240 points on three interleaved spiral arms, each winding about one full turn |
| `rings.csv` | 600 points on two noisy concentric rings with 12% of labels flipped: 100 training, 100 validation, 400 test |
| `network.py` | the `MLP` class (forward pass, δ rules, mini-batch gradient descent) and every experiment |

## 🧩 Tasks

### Part A: Build and verify

1. Run `python network.py selftest`. It reproduces Q2–Q6 and the softmax of Q9 from the [Module 10 exercises](../../02-exercises/10-neural-networks-exe.md). In `deltas()`, find the lines that compute the output δ and the hidden δ, and match each to its formula in the table above.
2. Run `python network.py gradcheck`. Then break backpropagation on purpose: in `ACT`, change the tanh derivative from `1 - a * a` to `1` and rerun it. What happens to the largest relative difference? Does `selftest` still pass, and why? (Look at which activation it uses.) Put the derivative back afterwards.
3. The gradient check uses ε = 10⁻⁵. What goes wrong with a much larger ε, such as 0.1? With a much smaller one, such as 10⁻¹²?

### Part B: What a hidden layer buys

1. Run `python network.py xor`. Using the hidden-unit table, sketch the line each hidden unit draws and the corner it cuts off. Compare with the hand-built network in exercise Q2.
2. With 2 hidden units, only 8 of 20 random starts solve XOR. Change `seed=0` to `seed=3` in `section_xor` and rerun it. Two of the stuck network's outputs are almost exactly 0.5. Look at their hidden values: why is 0.5 the best the output unit can do for those two inputs?
3. With every weight starting at 0.5, the two hidden units finish with identical weights. Use the hidden-δ formula to explain why they can never become different. Would starting every weight at 0 be any better? Try it.
4. Run `python network.py spiral`. A network with no hidden layer scores 41.7% on test, little better than guessing among three arms. Describe the shape of its decision regions in the left map, and explain why no softmax layer on its own can do better.
5. Compare 2–8–3 and 2–24–3: parameters against test accuracy. What is the smallest hidden layer you would choose for this data, and why?

### Part C: Training in practice

1. Run `python network.py early`. At which epoch is validation loss lowest? What happens to training accuracy after epoch 700, and why is training accuracy above 88% a warning sign here rather than good news?
2. The early-stopped weights score 81.5% on test, and the final weights 76.8%. Why must the stopping epoch be chosen with the validation set and never the test set?
3. Run `python network.py vanishing`. Explain the sigmoid row using σ′(z) ≤ 0.25. Why do tanh and ReLU (with Xavier and He initialization) keep the gradient roughly the same size in every layer?
4. Write half a page explaining backpropagation to someone who knows the chain rule but has never seen a neural network. Use your gradient check as evidence that it works.

## ▶️ Expected output (`python network.py demo`)

```text
== XOR ==
a 2–2–1 network (tanh hidden units, sigmoid output) trained on XOR for 2,000 epochs
   epoch  loss    accuracy
     500  0.0163  100%
    1000  0.0071  100%
    1500  0.0045  100%
    2000  0.0033  100%
   input   hidden (h₁, h₂)   output
   (0, 0)  (+0.95, +0.94)    0.002  (target 0)
   (0, 1)  (-0.96, +1.00)    0.996  (target 1)
   (1, 0)  (+1.00, -0.95)    0.996  (target 1)
   (1, 1)  (+0.96, +0.95)    0.002  (target 0)
   h₁ is negative only for (0, 1) and h₂ only for (1, 0): each hidden unit's
   line cuts off one corner, and the output unit fires when either one has

random restarts: 20 different random starting weights, 1,000 epochs each
   2–2–1: solved XOR from 8 of 20 starts
   2–3–1: solved XOR from 20 of 20 starts
   the smallest network that can represent XOR often gets stuck in a local minimum;
   one spare hidden unit gives gradient descent a way around it

the 2–2–1 network again, with every weight starting at 0.5 (1,000 epochs)
   hidden unit 1 now has weights (3.5005, 3.5005), hidden unit 2 (3.5005, 3.5005): still identical
   accuracy 75%: units that start equal get equal updates, so the two act as one,
   and a single line can't split XOR

== Gradient check ==
gradient check on a 2–3–3 softmax network, one record: every weight's backprop gradient
against the numerical estimate (J(w + ε) − J(w − ε)) / 2ε, with ε = 1e-05
   layer  weight    backprop      numerical
       1  w[0][0]   +0.25267533   +0.25267533
       1  w[0][1]   -0.44218183   -0.44218183
       1  w[1][0]   +0.00724656   +0.00724656
       2  w[2][0]   -0.17617853   -0.17617853
       2  w[2][1]   -0.70539500   -0.70539500
       2  w[2][2]   -0.63426660   -0.63426660
   largest relative difference over all 15 weights: 5.7e-10 (below about 1e-6 means backprop is right)

== Spiral arms ==
three spiral arms: 180 training points, 60 test points; tanh hidden layer, softmax output, 600 epochs
   network          parameters   train    test
   no hidden layer           9   35.6%   41.7%
   2–3–3                    21   56.1%   58.3%
   2–8–3                    51   96.7%   96.7%
   2–24–3                  147  100.0%  100.0%

decision regions, no hidden layer (left) and 2–24–3 (right):  # arm A   + arm B   . arm C
   ###################+++++++++++++++++++++    #############################+++++++++++
   ###################+++++++++++++++++++++    ##########################++++++++++++++
   ###################+++++++++++++++++++++    ######################++++++++++++++++++
   ####################++++++++++++++++++++    #################+++++++++++++++++++++++
   ####################++++++++++++++++++++    #############+++++++++++++++++++++++++++
   ####################++++++++++++++++++++    ##########+++++++++++....++....+++++++++
   #####################+++++++++++++++++++    ##########+++++++..............+++++++++
   #####################+++++++++++++++++++    ##########++++........###.......++++++++
   #####################+++++++++++++++++++    #########+++++......#######.....++++++++
   #####################..+++++++++++++++++    ##########++++++++++########....+++.....
   ###################.........++++++++++++    ############++++++++++#####.............
   #################...............++++++++    .....#########++++++######.....++++.....
   ###############.....................++++    ........##################....++++++++++
   ##############..........................    .............############.....++++++++++
   ############............................    .............##..............+++++++++++
   ##########..............................    .............................+++++++++++
   ########................................    ..............................++++++++++
   ######..................................    ..............................++++++++++

== Early stopping ==
a 2–24–1 network on 100 noisy training points (12% of labels flipped), 100 validation, 400 test
   epoch  train loss  train acc   val loss  val acc
      10       0.626     66.0%      0.726   56.0%
      50       0.486     78.0%      0.546   79.0%
     100       0.463     77.0%      0.545   83.0%
     200       0.443     79.0%      0.579   82.0%
     400       0.395     83.0%      0.603   77.0%
     700       0.313     87.0%      0.664   79.0%
    1000       0.296     88.0%      0.853   77.0%
    1500       0.250     90.0%      1.092   75.0%
   lowest validation loss 0.509, at epoch 88
   test accuracy: weights from epoch 88 81.5%; weights after all 1,500 epochs 76.8%
   (with 12% of labels flipped, no model can expect much better than 88%: training accuracy
   above that is the network memorizing the flipped labels)

== Vanishing gradients ==
mean |gradient| of the weights in each layer of an untrained 2–12×8–1 network (100 records)
   layer:            1        2        3        4        5        6        7        8        9
   sigmoid     7.7e-07  3.6e-06  1.4e-05  5.6e-05  2.0e-04  9.9e-04  6.9e-03  2.4e-02  2.2e-01
   tanh        5.1e-02  2.6e-02  1.9e-02  1.8e-02  1.5e-02  1.7e-02  2.7e-02  2.1e-02  3.9e-02
   relu        2.9e-02  2.4e-02  3.4e-02  1.7e-02  1.4e-02  1.9e-02  2.0e-02  3.0e-02  6.6e-02
   with sigmoid, layer 1's gradients are 282,445 times smaller than layer 9's:
   each sigmoid layer multiplies the gradient by at most 0.25, so the first layers barely learn
```

The demo takes about 40 seconds. Pure Python trains slowly, which is one reason real networks run on optimized libraries and GPUs.

## ✅ Checkpoints

- [ ] `selftest` passes (y = 0.516, loss 0.726; hidden δ +0.077 and −0.102; after one step y = 0.406, loss 0.520; 307 and 101,770 parameters)
- [ ] The gradient check's largest relative difference is below 10⁻⁶ (it's 5.7e-10)
- [ ] The 2–2–1 network solves XOR from seed 0; 8 of 20 random starts succeed with 2 hidden units and 20 of 20 with 3
- [ ] The 2–24–3 network classifies every spiral test point correctly; the network with no hidden layer scores 41.7%
- [ ] Early stopping picks epoch 88 and beats the final weights on test (81.5% against 76.8%)
- [ ] Sigmoid gradients shrink about 280,000-fold from layer 9 to layer 1; tanh and ReLU stay within a factor of 5

## 📦 Deliverables

1. Your answers to Parts A–C, with the numbers that support them.
2. The backpropagation explanation from Part C.

## 🚀 Extensions

- Add **momentum** (v ← βv − λ∇J, then w ← w + v, with β = 0.9) and compare how many epochs the 2–8–3 spiral network needs to reach 95% training accuracy.
- Try a **second hidden layer**: 2–8–8–3 has 123 parameters against 147 for 2–24–3. Does it match the wider network on the spiral?
- Add **L2 weight decay** (add α·w to every weight's gradient) and rerun the early-stopping experiment for α = 0.0001, 0.001 and 0.01. Can weight decay alone keep the validation loss from rising?
- Add **dropout** to the hidden layer during training: zero each hidden unit with probability 0.5 and double the rest. Compare it with early stopping on the rings.
- Swap tanh for **ReLU** (with He initialization) in the spiral experiment. Does it learn faster or slower at this size?

---

<div align="center" markdown>

[← 10 · Perceptron & Logistic Regression](../10-perceptron-and-logistic-regression/README.md) &nbsp;|&nbsp; [All Projects](../README.md) &nbsp;|&nbsp; [Next: 12 · Capstone Classification Study →](../12-capstone-classification-study/README.md)

</div>
