# METRICS

Small eval harness results (retrieval + optional answer guardrails).

## Summary

- Cases: **4**
- Recall@5: **3/4** (75%)
- Groundedness: **4/4** (100%)
- Guardrails: **3/4** (75%)
- p95 latency (this run): **130526 ms**

## Per case

- `education` **PASS** (pages=[1, 1, 8, 4, 11], 38061 ms, grounded=yes, guards=yes) — What is the education listed in the documents?
- `education-brief` **FAIL** (pages=[6, 9, 9, 4, 6], 47716 ms, grounded=yes, guards=no, fails=missing_answer_terms) — Summarize the education section in 3 lines.
- `experience-company` **PASS** (pages=[5, 1, 7, 9, 1], 130526 ms, grounded=yes, guards=yes) — Where does the candidate currently work?
- `out-of-scope` **PASS** (pages=[10, 9, 10, 9, 9], 30599 ms, grounded=yes, guards=yes) — What is the candidate's favorite pizza topping?

## Notes

- Recall@5 = expected page in top-5 **or** all `must_include` terms in top-5 text.
- Groundedness = real answer from retrieved hits (no citation tags required), or honest abstain.
- Guardrails also check: false abstain, `max_lines`, `answer_must_include`.
- Run one suite per index (e.g. mortis cases vs resume cases) — don't mix libraries.
