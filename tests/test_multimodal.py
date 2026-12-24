"""Table + image extraction must be retrievable as atomic chunks."""

import os
import tempfile
import unittest
from pathlib import Path

from rag_pipeline.pipeline import format_citation, run_ingest
from rag_pipeline.retrieve import hybrid_search
from tests.make_multimodal_pdf import build_multimodal_pdf


class MultimodalExtractionTest(unittest.TestCase):
    def test_table_and_graph_questions(self) -> None:
        previous = os.environ.get("STUDYBUDDY_LOW_MEMORY")
        os.environ["STUDYBUDDY_LOW_MEMORY"] = "0"
        try:
            self._assert_table_and_graph()
        finally:
            if previous is None:
                os.environ.pop("STUDYBUDDY_LOW_MEMORY", None)
            else:
                os.environ["STUDYBUDDY_LOW_MEMORY"] = previous

    def _assert_table_and_graph(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = build_multimodal_pdf(root / "notes.pdf")
            index_dir = root / "index"
            images_dir = root / "images"

            chunks = run_ingest(pdf_path, index_dir, images_dir=images_dir)
            kinds = {chunk.kind for chunk in chunks}
            self.assertIn("table", kinds)
            self.assertIn("image", kinds)
            self.assertTrue(any(images_dir.glob("*.png")))

            table_hits = hybrid_search(index_dir, "What is in the table?")
            self.assertGreaterEqual(len(table_hits), 1)
            self.assertTrue(
                any(hit.chunk.kind == "table" for hit in table_hits)
                or any("Apple" in hit.chunk.text and "Cherry" in hit.chunk.text for hit in table_hits)
            )
            top_table = next(
                (hit for hit in table_hits if hit.chunk.kind == "table"),
                table_hits[0],
            )
            cite = format_citation(
                top_table.chunk.file_name,
                top_table.chunk.page,
                top_table.chunk.kind,
            )
            self.assertIn("TABLE", cite) if top_table.chunk.kind == "table" else self.assertTrue(cite)

            graph_hits = hybrid_search(
                index_dir,
                "What is the trend in the graph?",
            )
            self.assertGreaterEqual(len(graph_hits), 1)
            self.assertTrue(
                any(hit.chunk.kind == "image" for hit in graph_hits)
                or any("rising" in hit.chunk.text.lower() for hit in graph_hits)
            )


if __name__ == "__main__":
    unittest.main()
