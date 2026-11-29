"""Small eval harness: retrieval + optional answer guardrails on labeled cases."""

from __future__ import annotations

import json
import time
from pathlib import Path

from rag_pipeline.answer import generate_answer
from rag_pipeline.evals.guardrails import GuardrailSpec, evaluate_answer_guardrails
from rag_pipeline.retrieve import hybrid_search
from rag_pipeline.types import EvalCase, EvalCaseResult, EvalReport


def run_evals(
    index_dir: Path,
    cases_path: Path,
    *,
    with_answers: bool = False,
) -> EvalReport:
    """Run each labeled case through hybrid search; optionally score answer guardrails."""
    cases = load_cases(cases_path)
    results: list[EvalCaseResult] = []
    retrieval_hits = 0
    answered = 0
    grounded = 0
    guardrail_passes = 0

    for case in cases:
        started = time.perf_counter()
        hits = hybrid_search(index_dir, case.question)
        recall_ok = _recall_at_5(case, hits)
        if recall_ok:
            retrieval_hits += 1

        grounded_flag: bool | None = None
        guard_pass: bool | None = None
        failures: tuple[str, ...] = ()
        if with_answers:
            answer = generate_answer(case.question, hits)
            answered += 1
            spec = GuardrailSpec(
                max_lines=case.max_lines,
                expect_abstain=case.expect_abstain,
                answer_must_include=case.answer_must_include,
            )
            guard = evaluate_answer_guardrails(
                answer.text,
                hits,
                spec,
                retrieval_must_include=case.must_include,
            )
            grounded_flag = guard.grounded
            guard_pass = guard.passed
            failures = guard.failures
            if grounded_flag:
                grounded += 1
            if guard_pass:
                guardrail_passes += 1

        latency_ms = (time.perf_counter() - started) * 1000.0
        results.append(
            EvalCaseResult(
                case_id=case.id,
                question=case.question,
                recall_at_5=recall_ok,
                grounded=grounded_flag,
                latency_ms=latency_ms,
                hit_pages=tuple(hit.chunk.page for hit in hits),
                guardrail_pass=guard_pass,
                guardrail_failures=failures,
            )
        )

    return EvalReport(
        cases=len(cases),
        retrieval_hits=retrieval_hits,
        answered=answered,
        grounded=grounded,
        guardrail_passes=guardrail_passes,
        latencies_ms=tuple(result.latency_ms for result in results),
        results=tuple(results),
    )


def load_cases(cases_path: Path) -> list[EvalCase]:
    """Load eval cases from a JSON file or all *.json files under a directory."""
    path = cases_path.resolve()
    files: list[Path]
    if path.is_dir():
        files = sorted(path.rglob("*.json"))
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(f"eval cases not found: {cases_path}")

    cases: list[EvalCase] = []
    for file in files:
        payload = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"eval file must be a JSON list: {file}")
        for item in payload:
            max_lines = item.get("max_lines")
            cases.append(
                EvalCase(
                    id=str(item["id"]),
                    question=str(item["question"]),
                    expected_pages=tuple(int(p) for p in item.get("expected_pages", [])),
                    must_include=tuple(str(s) for s in item.get("must_include", [])),
                    expected_answer=item.get("expected_answer"),
                    max_lines=int(max_lines) if max_lines is not None else None,
                    expect_abstain=bool(item.get("expect_abstain", False)),
                    answer_must_include=tuple(
                        str(s) for s in item.get("answer_must_include", [])
                    ),
                )
            )
    if not cases:
        raise ValueError(f"no eval cases under {cases_path}")
    return cases


def write_metrics_md(report: EvalReport, out_path: Path) -> None:
    """Write a human-readable METRICS.md snapshot for this small harness run."""
    lines = [
        "# METRICS",
        "",
        "Small eval harness results (retrieval + optional answer guardrails).",
        "",
        "## Summary",
        "",
        f"- Cases: **{report.cases}**",
        f"- Recall@5: **{report.retrieval_hits}/{report.cases}** ({report.recall_at_5:.0%})",
    ]
    if report.answered:
        lines.append(
            f"- Groundedness: **{report.grounded}/{report.answered}** "
            f"({(report.groundedness or 0):.0%})"
        )
        lines.append(
            f"- Guardrails: **{report.guardrail_passes}/{report.answered}** "
            f"({(report.guardrail_rate or 0):.0%})"
        )
    else:
        lines.append("- Groundedness / guardrails: _not run_ (use `--answers`)")
    p95 = report.p95_latency_ms
    if p95 is not None:
        lines.append(f"- p95 latency (this run): **{p95:.0f} ms**")
    lines.extend(["", "## Per case", ""])
    for result in report.results:
        mark = "PASS" if result.recall_at_5 else "FAIL"
        extras: list[str] = []
        if result.grounded is not None:
            extras.append(f"grounded={'yes' if result.grounded else 'no'}")
        if result.guardrail_pass is not None:
            extras.append(f"guards={'yes' if result.guardrail_pass else 'no'}")
            if result.guardrail_failures:
                extras.append("fails=" + ",".join(result.guardrail_failures))
        extra = (", " + ", ".join(extras)) if extras else ""
        lines.append(
            f"- `{result.case_id}` **{mark}** "
            f"(pages={list(result.hit_pages)}, {result.latency_ms:.0f} ms{extra}) "
            f"— {result.question}"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Recall@5 = expected page in top-5 **or** all `must_include` terms in top-5 text.",
            "- Groundedness = real answer from retrieved hits (no citation tags required), or honest abstain.",
            "- Guardrails also check: false abstain, `max_lines`, `answer_must_include`.",
            "- Run one suite per index (e.g. mortis cases vs resume cases) — don't mix libraries.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _recall_at_5(case: EvalCase, hits: list) -> bool:
    if not hits:
        return False
    pages = {hit.chunk.page for hit in hits}
    blob = " ".join(hit.chunk.text for hit in hits).lower()
    page_ok = True
    if case.expected_pages:
        page_ok = any(page in pages for page in case.expected_pages)
    terms_ok = True
    if case.must_include:
        terms_ok = all(term.lower() in blob for term in case.must_include)
    if case.expected_pages and case.must_include:
        return page_ok or terms_ok
    if case.expected_pages:
        return page_ok
    if case.must_include:
        return terms_ok
    return True
