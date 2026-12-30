# 10-04: Deep Learning

Neural networks are decades old, but around 2010–2012 they suddenly started winning: image recognition, speech recognition, then machine translation and language generation. What changed wasn't a new kind of neuron. It was **depth** (many layers), made trainable by faster hardware, much larger datasets, and a handful of training techniques. This lesson covers what "deep" means, why it became practical, and the core techniques: stochastic and mini-batch gradient descent, dropout, and early stopping, plus a brief map of the architectures that dominate today.

---

## What Makes Learning "Deep"?

**Deep learning** is training neural networks with many layers (beyond roughly 5–10, and today often dozens or hundreds).

```text
 Shallow network                        Deep network
 input → [hidden] → output              input → [h₁] → [h₂] → [h₃] → ... → [h₂₀] → output

                                         each layer builds features out of the previous layer's
                                         features: pixels → edges → textures → parts → objects
```

The key benefit is **representation learning**: instead of people hand-designing features ([03-04](03-04-dimensionality-and-feature-selection.md)), the early layers learn simple features and later layers combine them into increasingly abstract ones.

### Why it took off

| Enabler | Why it mattered |
|---------|-----------------|
| **Faster hardware (GPUs)** | Training is mostly matrix multiplication, which GPUs do massively in parallel; weeks became hours |
| **Much larger labeled datasets** | Deep networks have millions of parameters and need millions of examples to avoid overfitting |
| **Better activations (ReLU)** | Sigmoid and tanh saturate, so gradients shrink layer after layer (**vanishing gradients**); ReLU keeps them flowing |
| **Better training techniques** | Mini-batch SGD, dropout, careful initialization, normalization layers |

---

## Stochastic Gradient Descent (SGD)

Full-batch gradient descent ([09-02](09-02-gradient-descent.md)) computes the gradient over **all** training records before taking one step. With millions of records, that's far too slow.

**Stochastic gradient descent** computes the gradient from **one** randomly chosen record and updates immediately, then repeats with the next record:

```text
for each epoch:
    shuffle the records
    for each record i:
        w ← w − λ ∇J_i(w)          (gradient of the loss on record i alone)
```

| Pros | Cons |
|------|------|
| Very cheap updates: progress starts immediately | Each step is noisy (one record is a poor estimate of the full gradient) |
| The noise lets it **explore more broadly** and escape some poor regions | Hard to converge precisely; the final solution can wander |

## Mini-Batch SGD

The standard compromise: compute the gradient on a small **random batch** of records (often 32–256) and update.

```text
 Full batch:  ●───────────────────────────► smooth but slow, one step per epoch
 SGD:         ●╲╱╲╱╲╱╲╱╲╱╲╱╲╱╲╱╲╱╲──►       many cheap, jittery steps
 Mini-batch:  ●─╲─╱──╲─╱──╲─╱──►            fewer, steadier steps; uses GPU parallelism
```

Mini-batch SGD usually reaches a **better solution and converges better** than single-record SGD, while still being far cheaper per step than the full batch. Batch sizes are typically small. Variants such as momentum and Adam adapt the step for each weight and are the default optimizers in modern libraries.

---

## Dropout

Deep networks overfit easily: they have enough capacity to memorize the training set. **Dropout** (introduced in 2014) is a simple, effective defense:

```text
During training, for each mini-batch:
    each hidden unit is kept with probability 1 − p and dropped (output set to 0) with probability p
    only the kept units' weights are used and updated in this step
At test time:
    use all units (with outputs scaled so the expected total input stays the same)
```

```text
 Full network            Training step 1            Training step 2
   ● ● ● ●                 ● ✕ ● ✕                    ✕ ● ● ●
   ● ● ● ●      →          ✕ ● ● ●          →         ● ● ✕ ●
   ● ● ● ●                 ● ● ✕ ●                    ● ✕ ● ●
```

- A typical rate is **p = 0.5** for hidden layers (smaller for inputs).
- Units can't rely on specific partners being present, so each must learn features that are useful on their own: less co-adaptation, less memorization.
- Training on a different random sub-network every step is loosely like training a huge **ensemble** of networks and averaging them.
- Cost: **training takes longer** (each step updates only part of the network, so more epochs are needed).

---

## Early Stopping

Track the average training loss and validation loss after each epoch, and **stop where the validation loss starts rising**:

```text
 loss
  │●
  │ ●○
  │  ●○
  │   ● ○○            ○ ○ ○ ○   validation
  │    ●   ○○ ○ ○ ○ ○
  │     ●●
  │       ●●●●●●●●●●●●●●●●●●   training
  └──────────────┼─────────────── epoch
           best epoch: keep these weights
```

Practical details:

- Under SGD the validation curve is **noisy**, so don't stop at the first uptick. Keep a history, wait a set number of epochs ("patience") without improvement, then restore the weights from the best epoch.
- Early stopping is standard practice **even alongside** dropout and weight decay, because deep networks can overfit even with a lot of data.
- It's also free regularization: it costs nothing but a validation set.

---

## A Map of Deep Architectures

Fully connected layers ignore structure in the input. Specialized architectures build that structure in:

| Architecture | Built for | Key idea |
|--------------|-----------|----------|
| **Convolutional neural networks (CNNs)** | Images, also audio and some sequences | Small filters slide across the input and share weights, detecting the same pattern anywhere; pooling builds tolerance to small shifts |
| **Recurrent networks (RNNs, LSTMs, GRUs)** | Sequences: text, speech, time series | A hidden state carries information from one step to the next |
| **Transformers** | Text and, increasingly, everything | **Attention** lets each position weigh every other position directly; the basis of today's large language models |
| **Autoencoders** | Compression, denoising, anomaly detection | Learn to reconstruct the input through a narrow bottleneck |
| **Generative models (GANs, diffusion models)** | Generating images, audio, and other data | Learn the data distribution well enough to sample new examples |

All of them are trained with the same machinery from this module: a loss, backpropagation, and mini-batch gradient descent.

---

## When Deep Learning Fits

| Good fit | Poor fit |
|----------|----------|
| Raw, high-dimensional input (images, audio, text) | Small tabular datasets (trees, boosting, or logistic regression often win) |
| Very large labeled datasets (or a pretrained model to adapt) | Decisions that must be fully explained |
| Access to GPUs and training time | Tight compute or energy budgets |
| Patterns too complex to hand-engineer features for | Problems a simple, interpretable model already solves well |

**Transfer learning** softens the data requirement: start from a network pretrained on a huge dataset and fine-tune it on your smaller one.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Deep learning | Training neural networks with many layers |
| Representation learning | Layers learn features from raw data |
| Vanishing gradients | Gradients shrink through saturating layers; ReLU helps |
| SGD | Update from one record at a time |
| Mini-batch SGD | Update from a small random batch: the standard |
| Dropout | Randomly drop units (p ≈ 0.5) during training; reduces overfitting, slows training |
| Early stopping | Stop (and keep the best weights) when validation loss starts rising |
| CNN / RNN / Transformer | Images / sequences / attention over all positions |

## Common Mistakes

- Equating "deep learning" with "any neural network"; depth is the point.
- Leaving dropout switched on at prediction time.
- Stopping at the first rise in a noisy validation curve instead of using patience.
- Training a deep network from scratch on a few hundred records.
- Assuming deep learning is always the most accurate choice; on small tabular data it frequently isn't.

---

> **Exercises:** [10 · Neural Networks & Deep Learning exercises](../02-exercises/10-neural-networks-exe.md)
>
> **Quiz:** [Module 10 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=10)
>
> **Project:** [11 · Neural Network from Scratch](../04-projects/11-neural-network-from-scratch/README.md)

---

⬅️ Previous: [10-03: Training Neural Networks](10-03-training-neural-networks.md)  
➡️ Next: [All notes](README.md)
