"""Guest isolation, upload validation, and session cookie checks."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_pipeline.web.app import create_app


class GuestIsolationTest(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["STUDYBUDDY_STORAGE"] = "local"
        os.environ.pop("PORT", None)

    def test_two_guests_cannot_see_each_others_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(users_root=Path(tmp) / "users")
            guest_a = TestClient(app)
            guest_b = TestClient(app)

            self.assertEqual(guest_a.post("/api/auth/guest").status_code, 200)
            self.assertEqual(guest_b.post("/api/auth/guest").status_code, 200)
            id_a = guest_a.get("/api/me").json()["user_id"]
            id_b = guest_b.get("/api/me").json()["user_id"]
            self.assertNotEqual(id_a, id_b)
            self.assertTrue(id_a.startswith("guest_"))
            self.assertTrue(id_b.startswith("guest_"))

            up = guest_a.post(
                "/api/upload",
                files={"file": ("secret-a.txt", b"Guest A private notes about MORTIS.", "text/plain")},
            )
            self.assertEqual(up.status_code, 200, up.text)

            lib_a = guest_a.get("/api/library").json()["files"]
            lib_b = guest_b.get("/api/library").json()["files"]
            self.assertEqual([item["file_name"] for item in lib_a], ["secret-a.txt"])
            self.assertEqual(lib_b, [])

            ask_b = guest_b.post(
                "/api/ask",
                json={"question": "What does MORTIS improve?", "tags": []},
            )
            self.assertEqual(ask_b.status_code, 400)

    def test_repeat_guest_click_keeps_same_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(users_root=Path(tmp) / "users"))
            first = client.post("/api/auth/guest").json()["user_id"]
            second = client.post("/api/auth/guest").json()["user_id"]
            self.assertEqual(first, second)


class UploadValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["STUDYBUDDY_STORAGE"] = "local"
        os.environ.pop("PORT", None)

    def test_rejects_pdf_without_magic_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(users_root=Path(tmp) / "users"))
            client.post("/api/auth/guest")
            res = client.post(
                "/api/upload",
                files={"file": ("fake.pdf", b"not a pdf at all", "application/pdf")},
            )
            self.assertEqual(res.status_code, 400)
            self.assertIn("PDF", res.json()["detail"])

    def test_rejects_oversized_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(users_root=Path(tmp) / "users"))
            client.post("/api/auth/guest")
            huge = b"a" * (12 * 1024 * 1024 + 10)
            res = client.post(
                "/api/upload",
                files={"file": ("big.txt", huge, "text/plain")},
            )
            self.assertEqual(res.status_code, 413)

    def test_unauthenticated_upload_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(users_root=Path(tmp) / "users"))
            res = client.post(
                "/api/upload",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(res.status_code, 401)


class SessionSecretTest(unittest.TestCase):
    def test_production_rejects_weak_secret(self) -> None:
        previous_port = os.environ.get("PORT")
        previous_secret = os.environ.get("SESSION_SECRET")
        os.environ["PORT"] = "10000"
        os.environ["SESSION_SECRET"] = "change-me"
        os.environ["STUDYBUDDY_STORAGE"] = "local"
        try:
            with self.assertRaises(RuntimeError):
                create_app()
        finally:
            if previous_port is None:
                os.environ.pop("PORT", None)
            else:
                os.environ["PORT"] = previous_port
            if previous_secret is None:
                os.environ.pop("SESSION_SECRET", None)
            else:
                os.environ["SESSION_SECRET"] = previous_secret
