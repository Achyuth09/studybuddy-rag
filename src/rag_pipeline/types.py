"""Shared records passed between pipeline stages."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Block:
    """One layout unit on a page: text, table, or image-as-text."""

    kind: str  # text | table | image
    page: int
    text: str
    bbox: tuple[float, float, float, float] | None = None
    image_path: str | None = None


@dataclass(frozen=True)
class Page:
    """One PDF/text page made of ordered layout blocks."""

    number: int
    blocks: tuple[Block, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks if block.text.strip())


@dataclass(frozen=True)
class Document:
    id: str
    source: str
    file_name: str
    pages: tuple[Page, ...]
    tags: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    file_name: str
    page: int
    text: str
    index: int
    kind: str = "text"  # text | table | image
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)
    source: str = "rag"  # rag | cache


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    expected_pages: tuple[int, ...] = ()
    must_include: tuple[str, ...] = ()
    expected_answer: str | None = None
    max_lines: int | None = None
    expect_abstain: bool = False
    answer_must_include: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalCaseResult:
    case_id: str
    question: str
    recall_at_5: bool
    grounded: bool | None
    latency_ms: float
    hit_pages: tuple[int, ...]
    guardrail_pass: bool | None = None
    guardrail_failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalReport:
    cases: int
    retrieval_hits: int
    answered: int
    grounded: int
    guardrail_passes: int = 0
    latencies_ms: tuple[float, ...] = ()
    results: tuple[EvalCaseResult, ...] = ()

    @property
    def recall_at_5(self) -> float:
        return self.retrieval_hits / self.cases if self.cases else 0.0

    @property
    def groundedness(self) -> float | None:
        if self.answered <= 0:
            return None
        return self.grounded / self.answered

    @property
    def guardrail_rate(self) -> float | None:
        if self.answered <= 0:
            return None
        return self.guardrail_passes / self.answered

    @property
    def p95_latency_ms(self) -> float | None:
        if not self.latencies_ms:
            return None
        ordered = sorted(self.latencies_ms)
        idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
        return ordered[idx]
