"""Crash recovery and low-memory PDF extract."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_pipeline.cloud.db import fail_processing_documents
from rag_pipeline.extract.pdf_layout import extract_pdf_pages


class _Row:
    def __init__(self, user_id: str, doc_id: str, status: str) -> None:
        self.user_id = user_id
        self.id = doc_id
        self.status = status
        self.error = None


class _Session:
    def __init__(self, rows):
        self._rows = rows
        self.committed = False

    def scalars(self, _stmt):
        return self._rows

    def commit(self):
        self.committed = True


class InterruptedIngestTest(unittest.TestCase):
    def test_processing_rows_become_failed(self) -> None:
        rows = [
            _Row("user-a", "doc-1", "processing"),
            _Row("user-a", "doc-2", "processing"),
        ]
        session = _Session(rows)
        marked = fail_processing_documents(session, user_id="user-a")
        self.assertEqual(marked, [("user-a", "doc-1"), ("user-a", "doc-2")])
        self.assertTrue(all(row.status == "failed" for row in rows))
        self.assertTrue(session.committed)
        self.assertEqual(rows[0].error, "ingest interrupted")


class CloudCacheImportTest(unittest.TestCase):
    def test_cloud_cache_import_does_not_load_torch(self) -> None:
        import subprocess
        import sys

        script = (
            "import sys\n"
            "from rag_pipeline.cloud.cache import lookup_cache, invalidate_user_cache\n"
            "print('torch' in sys.modules)\n"
            "print('sentence_transformers' in sys.modules)\n"
        )
        env = os.environ.copy()
        src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        self.assertEqual(lines[-2:], ["False", "False"])


class LowMemoryPdfExtractTest(unittest.TestCase):
    def test_low_memory_extract_reads_page_text_without_pdfplumber(self) -> None:
        previous = os.environ.get("STUDYBUDDY_LOW_MEMORY")
        os.environ["STUDYBUDDY_LOW_MEMORY"] = "1"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                pdf_path = Path(tmp) / "notes.pdf"
                import pymupdf as fitz

                doc = fitz.open()
                page = doc.new_page()
                page.insert_text((72, 72), "MORTIS reuses the KV cache.")
                doc.save(pdf_path)
                doc.close()
                with patch("pdfplumber.open") as plumber:
                    pages = extract_pdf_pages(pdf_path, Path(tmp) / "images")
                    plumber.assert_not_called()
                self.assertEqual(len(pages), 1)
                blob = " ".join(block.text for block in pages[0].blocks)
                self.assertIn("MORTIS", blob)
        finally:
            if previous is None:
                os.environ.pop("STUDYBUDDY_LOW_MEMORY", None)
            else:
                os.environ["STUDYBUDDY_LOW_MEMORY"] = previous


class BatchedEmbedIngestTest(unittest.TestCase):
    def test_finish_ingest_embeds_in_small_batches(self) -> None:
        import numpy as np

        from rag_pipeline.types import Chunk, Document, Page, Block

        chunks = [
            Chunk(
                id=f"d:{i}",
                document_id="doc-1",
                file_name="notes.txt",
                page=1,
                text=f"chunk {i} body text",
                index=i,
                kind="text",
                tags=("notes",),
            )
            for i in range(20)
        ]
        document = Document(
            id="doc-1",
            source="notes.txt",
            file_name="notes.txt",
            pages=(
                Page(
                    number=1,
                    blocks=(Block(kind="text", page=1, text="chunk body", bbox=None),),
                ),
            ),
            tags=("notes",),
        )
        batch_sizes: list[int] = []

        def fake_embed(texts):
            batch_sizes.append(len(texts))
            return np.zeros((len(texts), 384), dtype=np.float32)

        class _Row:
            def __init__(self):
                self.status = "processing"
                self.file_name = "notes.txt"
                self.tags = []
                self.chunk_count = 0
                self.error = None
                self.id = "doc-1"

        row = _Row()

        class _Session:
            def get(self, _cls, _id):
                return row

            def add(self, _obj):
                return None

            def commit(self):
                return None

            def refresh(self, _obj):
                return None

            def expunge(self, _obj):
                return None

        class _CM:
            def __enter__(self):
                return _Session()

            def __exit__(self, *args):
                return False

        with (
            patch("rag_pipeline.cloud.pipeline.extract_documents", return_value=[document]),
            patch("rag_pipeline.cloud.pipeline.split_documents", return_value=chunks),
            patch("rag_pipeline.cloud.pipeline.auto_tag", return_value=["notes"]),
            patch("rag_pipeline.cloud.pipeline.embed_texts", side_effect=fake_embed),
            patch("rag_pipeline.cloud.pipeline.upsert_chunks"),
            patch("rag_pipeline.cloud.pipeline.get_session", return_value=_CM()),
            patch("rag_pipeline.cloud.pipeline.list_documents", return_value=[]),
            patch("rag_pipeline.cloud.pipeline._purge_document"),
            patch("rag_pipeline.cloud.cache.invalidate_user_cache"),
            patch("rag_pipeline.cloud.objects.put_bytes"),
        ):
            from rag_pipeline.cloud.pipeline import _finish_ingest

            _finish_ingest(
                user_id="user-a",
                document_id="doc-1",
                file_name="notes.txt",
                data=b"hello world",
            )

        self.assertEqual(batch_sizes, [16, 4])
        self.assertEqual(row.status, "ready")
        self.assertEqual(row.chunk_count, 20)


if __name__ == "__main__":
    unittest.main()
