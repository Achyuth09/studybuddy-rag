# METRICS

Small eval harness results (retrieval + optional answer guardrails).

## Summary

- Cases: **12**
- Recall@5: **12/12** (100%)
- Groundedness: **12/12** (100%)
- Guardrails: **12/12** (100%)
- p95 latency (this run): **52602 ms**

## Per case

- `mortis-what` **PASS** (pages=[1, 10, 10, 8, 8], 10428 ms, grounded=yes, guards=yes) — What is MORTIS?
- `jct-meaning` **PASS** (pages=[10, 8, 10, 9, 10], 6525 ms, grounded=yes, guards=yes) — What does JCT stand for?
- `kv-cache-problem` **PASS** (pages=[10, 9, 10, 8, 10], 52602 ms, grounded=yes, guards=yes) — What KV-cache problem does MORTIS try to solve?
- `re-layout` **PASS** (pages=[10, 8, 4, 9, 8], 95088 ms, grounded=yes, guards=yes) — What is adaptive prompt re-layout in MORTIS?
- `scheduling` **PASS** (pages=[8, 9, 6, 3, 10], 18092 ms, grounded=yes, guards=yes) — How does proactive KV-cache scheduling help?
- `speedup` **PASS** (pages=[10, 8, 9, 8, 8], 8013 ms, grounded=yes, guards=yes) — What JCT speedup does MORTIS report over SGLang?
- `table3` **PASS** (pages=[10, 9, 9, 10, 6], 19597 ms, grounded=yes, guards=yes) — What does Table 3 show about scheduling and re-layout?
- `ablation` **PASS** (pages=[10, 9, 10, 8, 8], 7920 ms, grounded=yes, guards=yes) — What is MORTIS-Relayout-only?
- `prefix-reuse` **PASS** (pages=[10, 8, 8, 9, 1], 12433 ms, grounded=yes, guards=yes) — How does MORTIS improve prefix cache reuse?
- `conclusion` **PASS** (pages=[10, 9, 7, 8, 4], 7270 ms, grounded=yes, guards=yes) — What does the paper conclude about MORTIS?
- `mortis-brief` **PASS** (pages=[7, 9, 4, 8, 8], 15079 ms, grounded=yes, guards=yes) — Summarize what MORTIS is in 3 lines.
- `mortis-out-of-scope` **PASS** (pages=[12, 9, 10, 10, 11], 8523 ms, grounded=yes, guards=yes) — What is the capital of Mars according to this paper?

## Notes

- Recall@5 = expected page in top-5 **or** all `must_include` terms in top-5 text.
- Groundedness = real answer from retrieved hits (no citation tags required), or honest abstain.
- Guardrails also check: false abstain, `max_lines`, `answer_must_include`.
- Run one suite per index (e.g. mortis cases vs resume cases) — don't mix libraries.
