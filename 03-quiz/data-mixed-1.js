// ============================================================================
//  Mixed Quizzes — cumulative re-mixes drawn from the 10 module pools.
//  Helpers are defined here (loaded first) and reused by data-mixed-2/3.js.
//  Each mixed quiz samples questions spread across modules (no in-quiz repeats).
// ============================================================================

// Gather all questions from the given module ids into one array.
function collectFrom(ids) {
  let all = [];
  ids.forEach(function (id) {
    if (Array.isArray(QUESTIONS[id])) all = all.concat(QUESTIONS[id]);
  });
  return all;
}

// Deterministically pick n items evenly spread across arr (avoids duplicates).
function sample(arr, n) {
  const out = [];
  const len = arr.length;
  if (len === 0) return out;
  if (n >= len) return arr.slice();
  const stride = len / n;
  const seen = new Set();
  for (let i = 0; i < n; i++) {
    let idx = Math.floor(i * stride) % len;
    while (seen.has(idx)) idx = (idx + 1) % len;
    seen.add(idx);
    out.push(arr[idx]);
  }
  return out;
}

// ── Mixed 1 — DATA (modules 01–04) ──────────────────────────────────────────
// Foundations, data quality, preprocessing, similarity: a 48-question pool,
// 30 shown per attempt.
QUESTIONS["mixed-1"] = [].concat(
  sample(collectFrom(["01"]), 12),
  sample(collectFrom(["02"]), 12),
  sample(collectFrom(["03"]), 12),
  sample(collectFrom(["04"]), 12)
);
