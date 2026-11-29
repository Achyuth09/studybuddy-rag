"""Answer guardrails scored by the eval harness (and reusable at ask-time).

These are document-agnostic checks on the *answer text* vs retrieved hits —
not special-cases for resumes or any one PDF.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_pipeline.types import Hit

_CITE_RE = re.compile(r"\[[^\]]+?\s-\s+p\.\d+", re.IGNORECASE)
_ABSTAIN = "i don't know based on your documents."


@dataclass(frozen=True)
class GuardrailSpec:
    """Optional per-case answer constraints."""

    max_lines: int | None = None
    expect_abstain: bool = False
    answer_must_include: tuple[str, ...] = ()
    # When retrieval clearly has must_include terms, refusing is a failure.
    forbid_false_abstain: bool = True


@dataclass(frozen=True)
class GuardrailResult:
    grounded: bool
    length_ok: bool
    abstain_ok: bool
    terms_ok: bool
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


def is_abstain(text: str) -> bool:
    lowered = text.strip().lower()
    return lowered.startswith("i don't know") or lowered.startswith("i dont know")


def has_citation(text: str) -> bool:
    return bool(_CITE_RE.search(text))


def hits_cover_terms(hits: list[Hit], terms: tuple[str, ...]) -> bool:
    if not terms:
        return False
    blob = " ".join(hit.chunk.text for hit in hits).lower()
    return all(term.lower() in blob for term in terms)


def evaluate_answer_guardrails(
    answer_text: str,
    hits: list[Hit],
    spec: GuardrailSpec,
    *,
    retrieval_must_include: tuple[str, ...] = (),
) -> GuardrailResult:
    """Score answer-side guardrails for one case."""
    failures: list[str] = []
    text = (answer_text or "").strip()
    abstained = is_abstain(text)

    if not text or text.startswith("LLM unavailable"):
        grounded = False
        failures.append("empty_or_llm_unavailable")
    elif spec.expect_abstain:
        grounded = abstained
        if not abstained:
            failures.append("expected_abstain")
    elif abstained:
        # Honest abstain is "grounded" only when evidence is missing.
        covered = hits_cover_terms(hits, retrieval_must_include)
        if spec.forbid_false_abstain and covered:
            grounded = False
            failures.append("false_abstain")
        else:
            grounded = True
    else:
        # Citations are optional in the product UI; grounded = real answer from hits.
        grounded = bool(hits) and not text.startswith("LLM unavailable")
        if not grounded:
            failures.append("ungrounded_answer")

    if spec.max_lines is not None:
        # Non-empty lines only — blank lines don't count as content.
        lines = [line for line in text.splitlines() if line.strip()]
        length_ok = len(lines) <= spec.max_lines
        if not length_ok:
            failures.append(f"too_many_lines:{len(lines)}>{spec.max_lines}")
    else:
        length_ok = True

    if spec.expect_abstain:
        abstain_ok = abstained
    elif abstained and spec.forbid_false_abstain and hits_cover_terms(
        hits, retrieval_must_include
    ):
        abstain_ok = False
    else:
        abstain_ok = True

    if spec.answer_must_include and not abstained:
        lowered = text.lower()
        terms_ok = all(term.lower() in lowered for term in spec.answer_must_include)
        if not terms_ok:
            failures.append("missing_answer_terms")
    else:
        terms_ok = True

    # Deduplicate while keeping order (false_abstain may be listed twice above).
    unique: list[str] = []
    for item in failures:
        if item not in unique:
            unique.append(item)

    return GuardrailResult(
        grounded=grounded,
        length_ok=length_ok,
        abstain_ok=abstain_ok,
        terms_ok=terms_ok,
        failures=tuple(unique),
    )
