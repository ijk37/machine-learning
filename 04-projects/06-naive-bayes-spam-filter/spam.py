#!/usr/bin/env python3
"""
spam.py: a multinomial Naive Bayes spam filter.

Standard library only.

  python spam.py evaluate                     train on 70%, test on 30%
  python spam.py words                        the most spam-like and ham-like words
  python spam.py explain "claim your prize"   each word's contribution to the verdict
  python spam.py threshold                    precision and recall as the spam threshold rises
  python spam.py smoothing                    what Laplace smoothing (and its absence) does
  python spam.py underflow                    why the filter adds logs instead of multiplying
  python spam.py demo                         all of the above
  python spam.py selftest                     check the arithmetic against hand calculations
"""
import argparse
import csv
import math
import random
import re
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
SEED = 37


def tokens(text):
    return re.findall(r"[a-z0-9$']+", text.lower())


def load(path="messages.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        return [(r["id"], r["label"], r["text"]) for r in csv.DictReader(f)]


def stratified_split(rows, test_fraction=0.3, seed=SEED):
    rng = random.Random(seed)
    train, test = [], []
    for label in sorted({r[1] for r in rows}):
        group = [r for r in rows if r[1] == label]
        rng.shuffle(group)
        cut = round(len(group) * test_fraction)
        test += group[:cut]
        train += group[cut:]
    return train, test


class NaiveBayes:
    """Multinomial Naive Bayes over word counts, with additive (Laplace) smoothing."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, rows):
        self.classes = sorted({label for _, label, _ in rows})
        self.docs = Counter(label for _, label, _ in rows)
        self.words = {c: Counter() for c in self.classes}
        for _, label, text in rows:
            self.words[label].update(tokens(text))
        self.vocab = set().union(*self.words.values())
        self.total = {c: sum(self.words[c].values()) for c in self.classes}
        return self

    def prior(self, c):
        return self.docs[c] / sum(self.docs.values())

    def p_word(self, w, c):
        return (self.words[c][w] + self.alpha) / (self.total[c] + self.alpha * len(self.vocab))

    def log_scores(self, text):
        scores = {}
        for c in self.classes:
            s = math.log(self.prior(c))
            for w in tokens(text):
                if w not in self.vocab:
                    continue                    # never seen in training: no evidence either way
                p = self.p_word(w, c)
                s += math.log(p) if p > 0 else -math.inf
            scores[c] = s
        return scores

    def posterior(self, text, c="spam"):
        scores = self.log_scores(text)
        if all(v == -math.inf for v in scores.values()):
            return 0.5                          # both classes impossible: no basis to choose
        top = max(scores.values())
        exp = {k: math.exp(v - top) if v > -math.inf else 0.0 for k, v in scores.items()}
        return exp[c] / sum(exp.values())


def metrics(model, rows, threshold=0.5):
    tp = fp = fn = tn = 0
    for _, label, text in rows:
        spam = model.posterior(text) > threshold
        if spam and label == "spam":
            tp += 1
        elif spam:
            fp += 1
        elif label == "spam":
            fn += 1
        else:
            tn += 1
    acc = (tp + tn) / len(rows)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, f1, (tp, fp, fn, tn)


# ── Sections ────────────────────────────────────────────────────────────────
def section_evaluate(rows):
    train, test = stratified_split(rows)
    nb = NaiveBayes().fit(train)
    print(f"training: {len(train)} messages ({nb.docs['spam']} spam, {nb.docs['ham']} ham); "
          f"vocabulary {len(nb.vocab)} words")
    print(f"priors: P(spam) = {nb.prior('spam'):.3f}, P(ham) = {nb.prior('ham'):.3f}; "
          f"words seen: spam {nb.total['spam']}, ham {nb.total['ham']}")
    acc, prec, rec, f1, (tp, fp, fn, tn) = metrics(nb, test)
    print(f"\ntest set: {len(test)} messages")
    print(f"                 predicted spam   predicted ham")
    print(f"   actual spam   {tp:>14}   {fn:>13}")
    print(f"   actual ham    {fp:>14}   {tn:>13}")
    print(f"   accuracy {acc:.1%}   precision {prec:.1%}   recall {rec:.1%}   F1 {f1:.3f}")
    wrong = [(i, lab, t, nb.posterior(t)) for i, lab, t in test if (nb.posterior(t) > 0.5) != (lab == "spam")]
    if wrong:
        print("   misclassified:")
        for i, lab, t, p in wrong:
            print(f"   {i} ({lab}, P(spam) = {p:.3f})  {t}")


def section_words(rows, k=8):
    train, _ = stratified_split(rows)
    nb = NaiveBayes().fit(train)
    ratio = {w: math.log(nb.p_word(w, "spam") / nb.p_word(w, "ham")) for w in nb.vocab}
    ranked = sorted(ratio.items(), key=lambda kv: (kv[1], kv[0]))   # ties in word order
    print("log-likelihood ratio  ln P(w | spam) / P(w | ham)  (positive = evidence for spam)")
    print("   most spam-like: " + ", ".join(f"{w} {r:+.2f}" for w, r in reversed(ranked[-k:])))
    print("   most ham-like:  " + ", ".join(f"{w} {r:+.2f}" for w, r in ranked[:k]))
    for w in ("free", "call", "won", "now"):
        if w in nb.vocab:
            print(f"   '{w}': spam count {nb.words['spam'][w]}, ham count {nb.words['ham'][w]}, "
                  f"ratio {ratio[w]:+.2f}")


def section_explain(rows, text):
    train, _ = stratified_split(rows)
    nb = NaiveBayes().fit(train)
    print(f"message: \"{text}\"")
    prior = math.log(nb.prior("spam") / nb.prior("ham"))
    print(f"   {'start (prior odds)':<22} {prior:+.2f}")
    total = prior
    for w in tokens(text):
        if w not in nb.vocab:
            print(f"   {w:<22}   skipped (not in the training vocabulary)")
            continue
        d = math.log(nb.p_word(w, "spam") / nb.p_word(w, "ham"))
        total += d
        print(f"   {w:<22} {d:+.2f}   running total {total:+.2f}")
    p = 1 / (1 + math.exp(-total))
    print(f"   log-odds {total:+.2f}  →  P(spam) = {p:.3f}  →  {'SPAM' if p > 0.5 else 'ham'}")


def section_threshold(rows):
    train, test = stratified_split(rows)
    nb = NaiveBayes().fit(train)
    print("raising the threshold: flag a message only when P(spam) is above it")
    print("   threshold  precision  recall  ham wrongly flagged  spam missed")
    for t in (0.5, 0.9, 0.99, 0.999, 0.9999):
        _, prec, rec, _, (tp, fp, fn, tn) = metrics(nb, test, t)
        print(f"   {t:<9}  {prec:>9.1%}  {rec:>6.1%}  {fp:>19}  {fn:>11}")


def section_smoothing(rows):
    train, test = stratified_split(rows)
    print("smoothing: P(w | c) = (count(w, c) + α) / (words in c + α × |V|)")
    print("   α       accuracy  precision  recall   decided by a veto   both classes vetoed")
    for alpha in (0.0, 0.01, 0.1, 1.0, 5.0, 20.0):
        nb = NaiveBayes(alpha).fit(train)
        acc, prec, rec, _, _ = metrics(nb, test)
        vetoes = [sum(v == -math.inf for v in nb.log_scores(t).values()) for _, _, t in test]
        print(f"   {alpha:<6g}  {acc:>8.1%}  {prec:>9.1%}  {rec:>6.1%}   {vetoes.count(1):>17}   "
              f"{vetoes.count(2):>19}")
    print(f"   (a veto: some word never appeared in one class's training messages, so that class "
          f"scores −∞)")
    nb0 = NaiveBayes(0.0).fit(train)
    example = "are you free for pizza tonight i won a gift card"
    s = nb0.log_scores(example)
    seen = [w for w in tokens(example) if w in nb0.vocab]
    veto = {c: [w for w in seen if nb0.words[c][w] == 0] for c in nb0.classes}
    print(f"   with α = 0, \"{example}\":")
    print(f"   log scores spam {s['spam']:.1f}, ham {s['ham']:.1f}; spam is vetoed by "
          f"{', '.join(veto['spam'])} and ham by {', '.join(veto['ham'])}")


def section_underflow(rows):
    train, _ = stratified_split(rows)
    nb = NaiveBayes().fit(train)
    text = " ".join(t for _, label, t in train if label == "ham")[:6000]
    words = [w for w in tokens(text) if w in nb.vocab]
    product = nb.prior("ham")
    for w in words:
        product *= nb.p_word(w, "ham")
    log_sum = math.log(nb.prior("ham")) + sum(math.log(nb.p_word(w, "ham")) for w in words)
    print(f"a long document of {len(words)} words, scored for the ham class:")
    print(f"   multiplying probabilities: {product}  (underflow: too small for a float)")
    print(f"   adding logarithms:         {log_sum:.1f}  (fine, and the comparison between classes still works)")
    print(f"   smallest positive float is about 5e-324, that is 10^{math.log10(5e-324):.0f}; "
          f"this product is 10^{log_sum / math.log(10):.0f}")


def selftest():
    b = 0.25 * 0.4 / (0.25 * 0.4 + 0.02 * 0.6)
    print(f"Bayes: 40% spam, word in 25% of spam and 2% of ham → P(spam | word) = {b:.3f}")
    assert round(b, 3) == 0.893
    tiny = [("a", "spam", "free money now"), ("b", "spam", "free offer"),
            ("c", "ham", "meeting now"), ("d", "ham", "lunch money")]
    nb = NaiveBayes(1.0).fit(tiny)
    print(f"tiny corpus: |V| = {len(nb.vocab)}, P(free | spam) = {nb.p_word('free', 'spam'):.4f} (3/11), "
          f"P(free | ham) = {nb.p_word('free', 'ham'):.4f} (1/10)")
    assert abs(nb.p_word("free", "spam") - 3 / 11) < 1e-12 and abs(nb.p_word("free", "ham") - 0.1) < 1e-12
    p = nb.posterior("free lunch")
    by_hand = 0.5 * (3 / 11) * (1 / 11) / (0.5 * (3 / 11) * (1 / 11) + 0.5 * (1 / 10) * (2 / 10))
    print(f"P(spam | 'free lunch') = {p:.4f}; by hand {by_hand:.4f}")
    assert abs(p - by_hand) < 1e-12
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description="Naive Bayes spam filter (standard library only).")
    ap.add_argument("command", choices=["evaluate", "words", "explain", "threshold", "smoothing",
                                        "underflow", "demo", "selftest"])
    ap.add_argument("text", nargs="?", default="urgent claim your free gift card now")
    ap.add_argument("--file", default="messages.csv")
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return
    rows = load(a.file)
    if a.command == "evaluate":
        section_evaluate(rows)
    elif a.command == "words":
        section_words(rows)
    elif a.command == "explain":
        section_explain(rows, a.text)
    elif a.command == "threshold":
        section_threshold(rows)
    elif a.command == "smoothing":
        section_smoothing(rows)
    elif a.command == "underflow":
        section_underflow(rows)
    else:
        parts = [("Evaluation", lambda: section_evaluate(rows)),
                 ("Which words matter", lambda: section_words(rows)),
                 ("Explaining one verdict", lambda: section_explain(rows, "urgent claim your free gift card now")),
                 ("Explaining a hard case", lambda: section_explain(rows, "are you free for dinner i won a gift card at the quiz")),
                 ("Thresholds", lambda: section_threshold(rows)),
                 ("Smoothing", lambda: section_smoothing(rows)),
                 ("Underflow", lambda: section_underflow(rows))]
        for i, (title, fn) in enumerate(parts):
            print(("\n" if i else "") + f"== {title} ==")
            fn()


if __name__ == "__main__":
    main()
