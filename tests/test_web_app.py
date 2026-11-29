"""Smoke tests for the upload + ask web app (guest auth + incremental)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_pipeline.web.app import create_app


class WebAppTest(unittest.TestCase):
    def test_home_guest_upload_ask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(users_root=Path(tmp) / "users")
            client = TestClient(app)

            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("StudyBuddy", home.text)

            # Unauthenticated library is blocked.
            lib = client.get("/api/library")
            self.assertEqual(lib.status_code, 401)

            guest = client.post("/api/auth/guest")
            self.assertEqual(guest.status_code, 200)
            self.assertTrue(guest.json()["authenticated"])

            lib2 = client.get("/api/library")
            self.assertEqual(lib2.status_code, 200)
            self.assertEqual(lib2.json()["files"], [])

            payload = (
                "notes.txt",
                b"MORTIS improves KV-cache reuse for LLM serving.",
                "text/plain",
            )
            up = client.post("/api/upload", files={"file": payload})
            self.assertEqual(up.status_code, 200, up.text)
            body = up.json()
            self.assertEqual(body["file_name"], "notes.txt")
            self.assertTrue(body["incremental"])
            self.assertGreater(body["chunks"], 0)

            ask = client.post(
                "/api/ask",
                json={"question": "What does MORTIS improve?", "tags": []},
            )
            self.assertEqual(ask.status_code, 200, ask.text)
            data = ask.json()
            self.assertTrue(data["answer"])


if __name__ == "__main__":
    unittest.main()
