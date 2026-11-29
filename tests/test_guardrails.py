"""Unit tests for answer guardrails (no LLM calls)."""

import unittest

from rag_pipeline.evals.guardrails import GuardrailSpec, evaluate_answer_guardrails
from rag_pipeline.types import Chunk, Hit


def _hit(text: str) -> Hit:
    return Hit(
        chunk=Chunk(
            id="c0",
            document_id="doc",
            file_name="notes.pdf",
            page=1,
            text=text,
            index=0,
        ),
        score=1.0,
    )


class GuardrailTest(unittest.TestCase):
    def test_false_abstain_when_evidence_present(self) -> None:
        hits = [_hit("EDUCATION Amity University B.Tech")]
        result = evaluate_answer_guardrails(
            "I don't know based on your documents.",
            hits,
            GuardrailSpec(),
            retrieval_must_include=("Amity",),
        )
        self.assertFalse(result.passed)
        self.assertIn("false_abstain", result.failures)

    def test_clean_answer_is_grounded_without_citations(self) -> None:
        hits = [_hit("MORTIS manages KV-cache.")]
        result = evaluate_answer_guardrails(
            "MORTIS manages KV-cache.",
            hits,
            GuardrailSpec(),
            retrieval_must_include=("MORTIS",),
        )
        self.assertTrue(result.grounded)
        self.assertTrue(result.passed)

    def test_max_lines(self) -> None:
        hits = [_hit("MORTIS is a system.")]
        text = "line1 [notes.pdf - p.1]\nline2\nline3\nline4"
        result = evaluate_answer_guardrails(
            text,
            hits,
            GuardrailSpec(max_lines=3),
        )
        self.assertFalse(result.length_ok)
        self.assertIn("too_many_lines:4>3", result.failures)

    def test_expect_abstain(self) -> None:
        hits = [_hit("Unrelated resume text.")]
        result = evaluate_answer_guardrails(
            "I don't know based on your documents.",
            hits,
            GuardrailSpec(expect_abstain=True),
        )
        self.assertTrue(result.passed)


if __name__ == "__main__":
    unittest.main()
