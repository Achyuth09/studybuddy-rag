"""Library API and UI expose processing/failed document status."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_pipeline.web.app import create_app


class LibraryStatusUiTest(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["STUDYBUDDY_STORAGE"] = "local"
        os.environ.pop("PORT", None)

    def test_home_renders_status_and_polls_during_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(users_root=Path(tmp) / "users"))
            html = client.get("/").text
            self.assertIn("item.status", html)
            self.assertIn("processing", html)
            self.assertIn("failed", html)
            self.assertIn("refreshLibrary()", html)
            self.assertIn("setInterval", html)

    def test_local_library_items_include_ready_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(users_root=Path(tmp) / "users"))
            client.post("/api/auth/guest")
            up = client.post(
                "/api/upload",
                files={"file": ("notes.txt", b"MORTIS improves KV-cache reuse.", "text/plain")},
            )
            self.assertEqual(up.status_code, 200, up.text)
            files = client.get("/api/library").json()["files"]
            self.assertEqual(files[0]["file_name"], "notes.txt")
            self.assertEqual(files[0]["status"], "ready")


if __name__ == "__main__":
    unittest.main()
