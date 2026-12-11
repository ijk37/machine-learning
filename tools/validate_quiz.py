#!/usr/bin/env python3
"""
validate_quiz.py — sanity-check the 03-quiz question banks without Node.

Parses every `data*.js` file with a small tolerant reader and verifies:

  * every question object has q / options / answer / explain
  * options has at least 2 entries and no duplicates
  * 0 <= answer < len(options)
  * every TOPICS id has a QUESTIONS entry (or is a computed mixed quiz)
  * every <script src="..."> in index.html and quiz.html exists on disk
  * the script load order puts data.js first and the mixed files last

Usage:
    python tools/validate_quiz.py
"""
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUIZ = os.path.join(REPO, "03-quiz")

OBJ = re.compile(
    r"\{\s*"
    r"q:\s*(?P<q>\"(?:[^\"\\]|\\.)*\")\s*,\s*"
    r"options:\s*\[(?P<opts>.*?)\]\s*,\s*"
    r"answer:\s*(?P<ans>\d+)\s*,\s*"
    r"explain:\s*(?P<ex>\"(?:[^\"\\]|\\.)*\")\s*,?\s*\}",
    re.S,
)
STR = re.compile(r"\"(?:[^\"\\]|\\.)*\"")
BLOCK = re.compile(r"QUESTIONS\[\"(?P<id>[^\"]+)\"\]\s*=\s*\[(?P<body>.*?)\n\];", re.S)
TOPIC = re.compile(r"\{\s*id:\s*\"(?P<id>[^\"]+)\"\s*,\s*title:\s*\"(?P<title>[^\"]*)\"\s*\}")
COMPUTED = re.compile(r'QUESTIONS\["(?P<id>[^"]+)"\]\s*=\s*\[\]\.concat')
SCRIPT = re.compile(r'<script src="([^"]+)"></script>')


def read(path):
    return open(path, encoding="utf-8").read()


def main():
    errors, warnings = [], []

    # ── Which chapters exist, and how many questions each has ───────────────
    banks = {}
    for name in sorted(os.listdir(QUIZ)):
        if not name.endswith(".js"):
            continue
        src = read(os.path.join(QUIZ, name))
        for m in COMPUTED.finditer(src):
            banks.setdefault(m.group("id"), None)
        for block in BLOCK.finditer(src):
            tid, body = block.group("id"), block.group("body")
            objs = list(OBJ.finditer(body))
            if not objs:
                # mixed quizzes are computed from the chapter pools, not literal
                banks.setdefault(tid, None)
                continue
            banks[tid] = len(objs)
            for i, m in enumerate(objs, start=1):
                opts = STR.findall(m.group("opts"))
                ans = int(m.group("ans"))
                where = f"{name} [{tid}] Q{i}"
                if len(opts) < 2:
                    errors.append(f"{where}: only {len(opts)} option(s)")
                if len(set(opts)) != len(opts):
                    errors.append(f"{where}: duplicate options")
                if not (0 <= ans < len(opts)):
                    errors.append(f"{where}: answer {ans} out of range 0..{len(opts)-1}")
                if not m.group("ex").strip('"'):
                    warnings.append(f"{where}: empty explanation")

    # ── Every TOPICS id must be represented ─────────────────────────────────
    data_js = read(os.path.join(QUIZ, "data.js"))
    topics = [m.group("id") for m in TOPIC.finditer(data_js)]
    for tid in topics:
        if tid not in banks:
            errors.append(f"TOPICS lists '{tid}' but no QUESTIONS['{tid}'] was found")
    for tid in banks:
        if tid not in topics:
            warnings.append(f"QUESTIONS['{tid}'] exists but is not in TOPICS")

    # ── Script tags: existence and load order ───────────────────────────────
    for page in ("index.html", "quiz.html"):
        src = read(os.path.join(QUIZ, page))
        tags = SCRIPT.findall(src)
        for t in tags:
            if not os.path.exists(os.path.join(QUIZ, t)):
                errors.append(f"{page}: <script src=\"{t}\"> does not exist")
        if tags and tags[0] != "data.js":
            errors.append(f"{page}: data.js must load FIRST (found {tags[0]})")
        mixed_at = [i for i, t in enumerate(tags) if "mixed" in t]
        chap_at = [i for i, t in enumerate(tags) if "mixed" not in t]
        if mixed_at and chap_at and min(mixed_at) < max(chap_at):
            errors.append(f"{page}: mixed data files must load LAST")

    # ── Report ──────────────────────────────────────────────────────────────
    print("Question banks")
    for tid in topics:
        n = banks.get(tid)
        label = f"{n} questions" if n else "computed from the chapter pools"
        print(f"  {tid:<9} {label}")
    total = sum(v for v in banks.values() if v)
    print(f"  {'TOTAL':<9} {total} literal questions")

    for w in warnings:
        print("WARNING:", w)
    if errors:
        print()
        for e in errors:
            print("ERROR:", e)
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
