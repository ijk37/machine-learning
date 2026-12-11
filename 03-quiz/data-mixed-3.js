// ── Mixed 3 — COMPREHENSIVE REVIEW (all 10 modules) ─────────────────────────
// 9 questions from every module: a 90-question pool, 40 shown per attempt.
// Offset sampling (reversed pools) so it overlaps less with Mixed 1 and 2.
QUESTIONS["mixed-3"] = [].concat(
  ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"].reduce(function (acc, id) {
    return acc.concat(sample(collectFrom([id]).slice().reverse(), 9));
  }, [])
);
