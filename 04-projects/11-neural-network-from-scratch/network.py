#!/usr/bin/env python3
"""
network.py: a multilayer perceptron with backpropagation, from scratch.

Standard library only.

  python network.py xor          a 2–2–1 network learns XOR; random restarts; why weights must start different
  python network.py gradcheck    backpropagation versus numerical derivatives
  python network.py spiral       hidden-layer size versus accuracy on three spiral arms, with maps
  python network.py early        early stopping on a small, noisy training set
  python network.py vanishing    gradient size per layer in a deep network: sigmoid, tanh, ReLU
  python network.py demo         all of the above
  python network.py selftest     check the code against the Module 10 exercises
"""
import argparse
import csv
import math
import random
import statistics
import sys
from operator import mul

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37


# ── Activations ─────────────────────────────────────────────────────────────
def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


# each activation: the function, and its derivative written in terms of its output a (or its input z)
ACT = {
    "sigmoid": (sigmoid, lambda a, z: a * (1 - a)),
    "tanh": (math.tanh, lambda a, z: 1 - a * a),
    "relu": (lambda z: z if z > 0 else 0.0, lambda a, z: 1.0 if z > 0 else 0.0),
}


def softmax(zs):
    m = max(zs)
    e = [math.exp(z - m) for z in zs]
    s = sum(e)
    return [v / s for v in e]


def dot(u, v):
    return sum(map(mul, u, v))


def count_parameters(sizes):
    return sum(a * b + b for a, b in zip(sizes, sizes[1:]))


# ── The network ─────────────────────────────────────────────────────────────
class MLP:
    """Fully connected layers; hidden activation of your choice; sigmoid (1 output) or softmax output.

    W[l][j][i] is the weight from unit i of layer l to unit j of layer l + 1; b[l][j] is unit j's bias.
    """

    def __init__(self, sizes, hidden="tanh", init="xavier", seed=SEED):
        rng = random.Random(seed)
        self.sizes, self.hidden = sizes, hidden
        self.W, self.b = [], []
        for n_in, n_out in zip(sizes, sizes[1:]):
            sd = math.sqrt(2 / n_in) if init == "he" else math.sqrt(2 / (n_in + n_out))   # He or Xavier
            self.W.append([[rng.gauss(0, sd) for _ in range(n_in)] for _ in range(n_out)])
            self.b.append([0.0] * n_out)

    def forward(self, x):
        """Returns the activations of every layer (input first) and every layer's net inputs z."""
        acts, zs = [list(x)], []
        f = ACT[self.hidden][0]
        last = len(self.W) - 1
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            a = acts[-1]
            z = [bj + dot(row, a) for row, bj in zip(W, b)]
            zs.append(z)
            if l < last:
                acts.append([f(v) for v in z])
            elif len(z) == 1:
                acts.append([sigmoid(z[0])])
            else:
                acts.append(softmax(z))
        return acts, zs

    def predict_proba(self, x):
        return self.forward(x)[0][-1]

    def predict(self, x):
        p = self.predict_proba(x)
        return (1 if p[0] > 0.5 else 0) if len(p) == 1 else max(range(len(p)), key=p.__getitem__)

    def loss(self, x, y):
        """Cross-entropy for one record."""
        p = self.predict_proba(x)
        if len(p) == 1:
            q = min(max(p[0], 1e-12), 1 - 1e-12)
            return -math.log(q) if y == 1 else -math.log(1 - q)
        return -math.log(max(p[y], 1e-12))

    def deltas(self, x, y):
        """A forward pass, then δ for every layer, working backwards (the δ rules from the notes)."""
        acts, zs = self.forward(x)
        out = acts[-1]
        if len(out) == 1:
            delta = [out[0] - y]                           # sigmoid + cross-entropy: y − y*
        else:
            delta = [p - (1 if k == y else 0) for k, p in enumerate(out)]   # softmax + cross-entropy
        deriv = ACT[self.hidden][1]
        ds = [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            ds[l] = delta
            if l:                                          # hidden δ = (Σ δ_next · weight) · f′
                back = [dot(column, delta) for column in zip(*self.W[l])]
                delta = [g * deriv(a, z) for g, a, z in zip(back, acts[l], zs[l - 1])]
        return acts, ds

    def backward(self, x, y):
        """Gradients of one record's loss: each weight's gradient is δ × the input to that weight."""
        acts, ds = self.deltas(x, y)
        dW = [[[d * v for v in acts[l]] for d in ds[l]] for l in range(len(self.W))]
        return dW, [list(d) for d in ds]

    def step(self, batch, lr):
        """One gradient-descent step on the mean loss of a batch of records."""
        gW = [[[0.0] * len(row) for row in W] for W in self.W]
        gb = [[0.0] * len(b) for b in self.b]
        for x, y in batch:
            acts, ds = self.deltas(x, y)
            for l, delta in enumerate(ds):
                a_in, G, g = acts[l], gW[l], gb[l]
                for j, d in enumerate(delta):
                    G[j] = [gv + d * v for gv, v in zip(G[j], a_in)]
                    g[j] += d
        k = lr / len(batch)
        for l in range(len(self.W)):
            self.W[l] = [[w - k * gv for w, gv in zip(row, G)] for row, G in zip(self.W[l], gW[l])]
            self.b[l] = [bj - k * gv for bj, gv in zip(self.b[l], gb[l])]

    def fit(self, data, epochs, lr, batch=10, seed=SEED, every=None):
        """Mini-batch gradient descent; with `every`, records (epoch, loss, accuracy) that often."""
        rng = random.Random(seed)
        idx = list(range(len(data)))
        history = []
        for e in range(1, epochs + 1):
            rng.shuffle(idx)
            for s in range(0, len(idx), batch):
                self.step([data[i] for i in idx[s:s + batch]], lr)
            if every and e % every == 0:
                history.append((e, mean_loss(self, data), accuracy(self, data)))
        return history


def mean_loss(net, data):
    return statistics.mean(net.loss(x, y) for x, y in data)


def accuracy(net, data):
    return sum(1 for x, y in data if net.predict(x) == y) / len(data)


def load(path, label):
    with open(path, newline="", encoding="utf-8") as f:
        return [((float(r["x1"]), float(r["x2"])), int(r[label])) for r in csv.DictReader(f)]


def ascii_map(net, marks, lo=-1.1, hi=1.1, width=40, height=18):
    """The predicted class at each character cell of a square region."""
    lines = []
    for row in range(height):
        y = hi - (row + 0.5) * (hi - lo) / height
        lines.append("".join(marks[net.predict((lo + (c + 0.5) * (hi - lo) / width, y))]
                             for c in range(width)))
    return lines


# ── Sections ────────────────────────────────────────────────────────────────
XOR = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]


def section_xor():
    net = MLP([2, 2, 1], hidden="tanh", seed=0)
    hist = net.fit(XOR, epochs=2000, lr=0.5, batch=4, every=500)
    print("a 2–2–1 network (tanh hidden units, sigmoid output) trained on XOR for 2,000 epochs")
    print("   epoch  loss    accuracy")
    for e, l, a in hist:
        print(f"   {e:>5}  {l:.4f}  {a:.0%}")
    print("   input   hidden (h₁, h₂)   output")
    for x, y in XOR:
        acts, _ = net.forward(x)
        print(f"   {x}  ({acts[1][0]:+.2f}, {acts[1][1]:+.2f})    {acts[-1][0]:.3f}  (target {y})")
    neg = [[str(x) for x, _ in XOR if net.forward(x)[0][1][k] < 0] for k in range(2)]
    if accuracy(net, XOR) == 1.0 and len(neg[0]) == len(neg[1]) == 1:
        print(f"   h₁ is negative only for {neg[0][0]} and h₂ only for {neg[1][0]}: each hidden unit's")
        print("   line cuts off one corner, and the output unit fires when either one has")
    else:
        print("   this start got stuck: look for inputs that share the same hidden values")

    print("\nrandom restarts: 20 different random starting weights, 1,000 epochs each")
    for hidden in (2, 3):
        solved = 0
        for s in range(20):
            trial = MLP([2, hidden, 1], hidden="tanh", seed=s)
            trial.fit(XOR, epochs=1000, lr=0.5, batch=4)
            solved += accuracy(trial, XOR) == 1.0
        print(f"   2–{hidden}–1: solved XOR from {solved} of 20 starts")
    print("   the smallest network that can represent XOR often gets stuck in a local minimum;")
    print("   one spare hidden unit gives gradient descent a way around it")

    same = MLP([2, 2, 1], hidden="tanh")
    same.W = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5]]]
    same.fit(XOR, epochs=1000, lr=0.5, batch=4)
    w = same.W[0]
    print("\nthe 2–2–1 network again, with every weight starting at 0.5 (1,000 epochs)")
    print(f"   hidden unit 1 now has weights ({w[0][0]:.4f}, {w[0][1]:.4f}), "
          f"hidden unit 2 ({w[1][0]:.4f}, {w[1][1]:.4f}): still identical")
    print(f"   accuracy {accuracy(same, XOR):.0%}: units that start equal get equal updates, so the two act as one,")
    print("   and a single line can't split XOR")


def section_gradcheck():
    net = MLP([2, 3, 3], hidden="tanh", seed=5)
    x, y = (0.4, -0.7), 2
    dW, _ = net.backward(x, y)
    eps = 1e-5
    rows = []
    for l, W in enumerate(net.W):
        for j, row in enumerate(W):
            for i, orig in enumerate(row):
                row[i] = orig + eps
                up = net.loss(x, y)
                row[i] = orig - eps
                down = net.loss(x, y)
                row[i] = orig
                rows.append((l, j, i, dW[l][j][i], (up - down) / (2 * eps)))
    worst = max(abs(b - n) / max(1e-12, abs(b) + abs(n)) for *_, b, n in rows)
    print("gradient check on a 2–3–3 softmax network, one record: every weight's backprop gradient")
    print(f"against the numerical estimate (J(w + ε) − J(w − ε)) / 2ε, with ε = {eps:g}")
    print("   layer  weight    backprop      numerical")
    for l, j, i, b, n in rows[:3] + rows[-3:]:
        print(f"   {l + 1:>5}  w[{j}][{i}]   {b:+.8f}   {n:+.8f}")
    print(f"   largest relative difference over all {len(rows)} weights: {worst:.1e} "
          f"(below about 1e-6 means backprop is right)")


def section_spiral():
    data = load("spiral.csv", "arm")
    rng = random.Random(SEED)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    train, test = [data[i] for i in idx[:180]], [data[i] for i in idx[180:]]
    print(f"three spiral arms: {len(train)} training points, {len(test)} test points; "
          f"tanh hidden layer, softmax output, 600 epochs")
    print("   network          parameters   train    test")
    nets = {}
    for hidden in (0, 3, 8, 24):
        sizes = [2, 3] if hidden == 0 else [2, hidden, 3]
        net = MLP(sizes, hidden="tanh", seed=SEED)
        net.fit(train, epochs=600, lr=0.5, batch=10)
        nets[hidden] = net
        name = "no hidden layer" if hidden == 0 else f"2–{hidden}–3"
        print(f"   {name:<15}  {count_parameters(sizes):>10}  {accuracy(net, train):>6.1%}  {accuracy(net, test):>6.1%}")
    print("\ndecision regions, no hidden layer (left) and 2–24–3 (right):  # arm A   + arm B   . arm C")
    for a, b in zip(ascii_map(nets[0], "#+."), ascii_map(nets[24], "#+.")):
        print(f"   {a}    {b}")


def section_early():
    data = load("rings.csv", "outer")
    train, val, test = data[:100], data[100:200], data[200:]
    net = MLP([2, 24, 1], hidden="tanh", seed=SEED)
    rng = random.Random(SEED)
    best = (float("inf"), 0, None)
    print(f"a 2–24–1 network on {len(train)} noisy training points (12% of labels flipped), "
          f"{len(val)} validation, {len(test)} test")
    print("   epoch  train loss  train acc   val loss  val acc")
    for e in range(1, 1501):
        idx = list(range(len(train)))
        rng.shuffle(idx)
        for s in range(0, len(idx), 10):
            net.step([train[i] for i in idx[s:s + 10]], 0.3)
        vl = mean_loss(net, val)
        if vl < best[0]:
            best = (vl, e, ([[r[:] for r in W] for W in net.W], [b[:] for b in net.b]))
        if e in (10, 50, 100, 200, 400, 700, 1000, 1500):
            print(f"   {e:>5}  {mean_loss(net, train):>10.3f}  {accuracy(net, train):>8.1%}  "
                  f"{vl:>9.3f}  {accuracy(net, val):>6.1%}")
    final_test = accuracy(net, test)
    net.W, net.b = best[2]
    print(f"   lowest validation loss {best[0]:.3f}, at epoch {best[1]}")
    print(f"   test accuracy: weights from epoch {best[1]} {accuracy(net, test):.1%}; "
          f"weights after all 1,500 epochs {final_test:.1%}")
    print("   (with 12% of labels flipped, no model can expect much better than 88%: training accuracy")
    print("   above that is the network memorizing the flipped labels)")


def section_vanishing():
    rng = random.Random(SEED)
    batch = [((rng.uniform(-1, 1), rng.uniform(-1, 1)), rng.randint(0, 1)) for _ in range(100)]
    sizes = [2] + [12] * 8 + [1]
    print("mean |gradient| of the weights in each layer of an untrained 2–12×8–1 network (100 records)")
    print("   layer:      " + "  ".join(f"{l:>7}" for l in range(1, len(sizes))))
    ratios = {}
    for act, init in (("sigmoid", "xavier"), ("tanh", "xavier"), ("relu", "he")):
        net = MLP(sizes, hidden=act, init=init, seed=SEED)
        totals = [0.0] * (len(sizes) - 1)
        for x, y in batch:
            dW, _ = net.backward(x, y)
            for l, W in enumerate(dW):
                totals[l] += statistics.mean(abs(v) for row in W for v in row)
        ratios[act] = totals[-1] / totals[0]
        print(f"   {act:<8}    " + "  ".join(f"{t / len(batch):>7.1e}" for t in totals))
    print(f"   with sigmoid, layer 1's gradients are {ratios['sigmoid']:,.0f} times smaller than layer 9's:")
    print("   each sigmoid layer multiplies the gradient by at most 0.25, so the first layers barely learn")


def selftest():
    """Reproduce the Module 10 exercises: Q2, Q3, Q4, Q5, Q6 and the softmax of Q9."""
    step01 = lambda z: 1 if z >= 0 else 0
    hand = [step01(step01(a + b - 0.5) + step01(1.5 - a - b) - 1.5) for (a, b), _ in XOR]
    print(f"Q2 hand-built step network on the XOR inputs: {hand}")
    assert hand == [y for _, y in XOR]

    w, after = [0.0, 0.0, 0.0], []
    for _ in range(6):                                 # perceptron rule on AND, targets ±1, λ = 0.5
        mistakes = 0
        for (a, b), t in (((0, 0), -1), ((0, 1), -1), ((1, 0), -1), ((1, 1), 1)):
            xt = (1, a, b)
            yhat = 1 if dot(w, xt) >= 0 else -1
            if yhat != t:
                mistakes += 1
                w = [wi + 0.5 * (t - yhat) * xi for wi, xi in zip(w, xt)]
        after.append((tuple(int(v) for v in w), mistakes))
    print(f"Q3 perceptron on AND: w = {after[0][0]} after epoch 1, {after[4][0]} after epoch 5, "
          f"{after[5][1]} mistakes in epoch 6")
    assert after[0][0] == (0, 1, 1) and after[4][0] == (-3, 2, 1) and after[5][1] == 0

    print(f"Q4 parameter counts: 8–16–8–3 → {count_parameters([8, 16, 8, 3])}, "
          f"784–128–10 → {count_parameters([784, 128, 10]):,}")
    assert count_parameters([8, 16, 8, 3]) == 307 and count_parameters([784, 128, 10]) == 101770

    net = MLP([2, 2, 1], hidden="sigmoid")
    net.W = [[[0.4, -0.2], [0.3, 0.5]], [[0.6, -0.8]]]
    net.b = [[0.1, -0.4], [0.2]]
    x, y = (0.5, 1.0), 0
    acts, _ = net.forward(x)
    print(f"Q5 forward pass: h = ({acts[1][0]:.3f}, {acts[1][1]:.3f}), y = {acts[2][0]:.3f}, "
          f"loss = {net.loss(x, y):.3f}")
    assert (round(acts[2][0], 3), round(net.loss(x, y), 3)) == (0.516, 0.726)
    _, db = net.backward(x, y)
    print(f"Q6 output δ {db[1][0]:+.3f}; hidden δ {db[0][0]:+.3f}, {db[0][1]:+.3f}")
    assert (round(db[0][0], 3), round(db[0][1], 3)) == (0.077, -0.102)
    net.step([(x, y)], 0.5)
    print(f"   after one update (λ = 0.5): y = {net.predict_proba(x)[0]:.3f}, loss = {net.loss(x, y):.3f}")
    assert (round(net.predict_proba(x)[0], 3), round(net.loss(x, y), 3)) == (0.406, 0.520)

    print(f"Q9 softmax(2, 1, 0) = ({', '.join(f'{p:.3f}' for p in softmax([2, 1, 0]))})")
    assert [round(p, 3) for p in softmax([2, 1, 0])] == [0.665, 0.245, 0.09]
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description="A neural network from scratch (standard library only).")
    ap.add_argument("command", choices=["xor", "gradcheck", "spiral", "early", "vanishing", "demo", "selftest"])
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return
    sections = {"xor": ("XOR", section_xor), "gradcheck": ("Gradient check", section_gradcheck),
                "spiral": ("Spiral arms", section_spiral), "early": ("Early stopping", section_early),
                "vanishing": ("Vanishing gradients", section_vanishing)}
    if a.command in sections:
        sections[a.command][1]()
        return
    for i, (title, fn) in enumerate(sections.values()):
        print(("\n" if i else "") + f"== {title} ==")
        fn()


if __name__ == "__main__":
    main()
