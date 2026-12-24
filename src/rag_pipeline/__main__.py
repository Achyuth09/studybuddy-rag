"""CLI: python -m rag_pipeline ingest|search|ask|eval|serve"""

import argparse
import os
from pathlib import Path

from rag_pipeline.citations import format_citation
from rag_pipeline.env import load_env


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(description="RAG pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Extract, chunk, embed, and store")
    ingest.add_argument("--source", type=Path, default=Path("data/raw"))
    ingest.add_argument("--index", type=Path, default=Path("data/index"))
    ingest.add_argument("--images", type=Path, default=Path("data/images"))
    ingest.add_argument(
        "--incremental",
        action="store_true",
        help="Merge into existing index (parse only --source; keep other files)",
    )

    search = sub.add_parser("search", help="Hybrid search over the index")
    search.add_argument("question", type=str)
    search.add_argument("--index", type=Path, default=Path("data/index"))

    ask = sub.add_parser("ask", help="Retrieve + LLM answer with citations")
    ask.add_argument("question", type=str)
    ask.add_argument("--index", type=Path, default=Path("data/index"))
    ask.add_argument("--cache", type=Path, default=Path("data/cache.db"))

    evaluate = sub.add_parser("eval", help="Run the small eval harness")
    evaluate.add_argument("--index", type=Path, default=Path("data/index_mortis"))
    evaluate.add_argument("--cases", type=Path, default=Path("evals/cases/mortis"))
    evaluate.add_argument("--metrics", type=Path, default=Path("METRICS.md"))
    evaluate.add_argument(
        "--answers",
        action="store_true",
        help="Also generate answers and score guardrails (uses LLM)",
    )

    # Render/Railway set PORT; bind all interfaces when deploying.
    default_port = int(os.environ.get("PORT", "8000"))
    default_host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    serve = sub.add_parser("serve", help="Run upload + ask web app")
    serve.add_argument("--host", type=str, default=default_host)
    serve.add_argument("--port", type=int, default=default_port)

    args = parser.parse_args()
    if args.command == "ingest":
        from rag_pipeline.pipeline import run_ingest

        chunks = run_ingest(
            args.source,
            args.index,
            images_dir=args.images,
            incremental=args.incremental,
        )
        kinds: dict[str, int] = {}
        for chunk in chunks:
            kinds[chunk.kind] = kinds.get(chunk.kind, 0) + 1
        meta_path = args.index / "meta.json"
        shard_note = ""
        if meta_path.exists():
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            shard_note = f" shards={meta.get('shard_sizes', {})}"
        print(f"stored {len(chunks)} chunks in {args.index} ({kinds}){shard_note}")
        return

    if args.command == "search":
        from rag_pipeline.retrieve.hybrid import hybrid_search

        hits = hybrid_search(args.index, args.question)
        for i, hit in enumerate(hits, start=1):
            cite = format_citation(hit.chunk.file_name, hit.chunk.page, hit.chunk.kind)
            rerank = (
                f"rerank={hit.rerank_score:.3f} "
                if hit.rerank_score is not None
                else ""
            )
            print(
                f"[{i}] score={hit.score:.3f} {rerank}"
                f"dense={hit.dense_score:.3f} sparse={hit.sparse_score:.3f} "
                f"{cite} id={hit.chunk.id}"
            )
            print(hit.chunk.text[:240].replace("\n", " "))
            print()
        return

    if args.command == "ask":
        from rag_pipeline.pipeline import run_query

        answer = run_query(args.index, args.question, cache_path=args.cache)
        print(f"source={answer.source}")
        print(answer.text)
        print()
        print("Sources:")
        for hit in answer.hits:
            print(
                "-",
                format_citation(hit.chunk.file_name, hit.chunk.page, hit.chunk.kind),
            )
        return

    if args.command == "eval":
        from rag_pipeline.evals import run_evals
        from rag_pipeline.evals.runner import write_metrics_md

        report = run_evals(args.index, args.cases, with_answers=args.answers)
        write_metrics_md(report, args.metrics)
        print(
            f"Recall@5 {report.retrieval_hits}/{report.cases} ({report.recall_at_5:.0%})"
        )
        if report.answered:
            print(
                f"Groundedness {report.grounded}/{report.answered} "
                f"({(report.groundedness or 0):.0%})"
            )
            print(
                f"Guardrails {report.guardrail_passes}/{report.answered} "
                f"({(report.guardrail_rate or 0):.0%})"
            )
        if report.p95_latency_ms is not None:
            print(f"p95 latency {report.p95_latency_ms:.0f} ms")
        print(f"wrote {args.metrics}")
        for result in report.results:
            mark = "PASS" if result.recall_at_5 else "FAIL"
            guard = ""
            if result.guardrail_pass is not None:
                guard = " guards=OK" if result.guardrail_pass else (
                    " guards=FAIL:" + ",".join(result.guardrail_failures)
                )
            print(
                f"  [{mark}] {result.case_id} pages={list(result.hit_pages)}{guard}"
            )
        return

    if args.command == "serve":
        import uvicorn

        from rag_pipeline.web import create_app

        print(f"StudyBuddy at http://{args.host}:{args.port}")
        uvicorn.run(create_app(), host=args.host, port=args.port)
        return


if __name__ == "__main__":
    main()
