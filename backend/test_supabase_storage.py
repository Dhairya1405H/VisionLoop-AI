import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

os.environ.setdefault("GEMINI_API_KEY", "test-only")

from fastapi.testclient import TestClient

from backend import auth, main, supabase_storage
from backend.synthetic_evaluation import (
    SyntheticEvaluationConfig,
    SyntheticEvaluationRun,
    append_synthetic_evaluation_run,
    read_synthetic_evaluation_runs,
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes | object, status: int = 200) -> None:
        if isinstance(body, (bytes, bytearray)):
            self._raw = bytes(body)
        else:
            self._raw = json.dumps(body).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class SupabaseStorageAdapterTests(unittest.TestCase):
    def test_disabled_by_default_and_enabled_with_env_vars(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(supabase_storage.is_supabase_enabled())

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co/",
                "SUPABASE_SECRET_KEY": "sb_secret_test_value",
            },
            clear=True,
        ):
            self.assertTrue(supabase_storage.is_supabase_enabled())
            self.assertEqual(
                supabase_storage.get_supabase_config(),
                ("https://ijwzboxhiaqoojxuktbw.supabase.co", "sb_secret_test_value"),
            )

    def test_http_errors_never_leak_secret_key(self):
        secret = "sb_secret_never_leak_me"
        err = HTTPError(
            url="https://ijwzboxhiaqoojxuktbw.supabase.co/rest/v1/users",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=BytesIO(b"{}"),
        )
        with (
            patch.dict(
                os.environ,
                {
                    "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co",
                    "SUPABASE_SECRET_KEY": secret,
                },
                clear=True,
            ),
            patch("backend.supabase_storage.urlopen", side_effect=err),
        ):
            with self.assertRaises(supabase_storage.SupabaseStorageError) as ctx:
                supabase_storage.sb_read_users()
            self.assertNotIn(secret, str(ctx.exception))
            self.assertIn("HTTP 401", str(ctx.exception))

    def test_rest_get_all_paginates_with_range_headers_and_stops_cleanly(self):
        ranges_seen: list[str | None] = []

        def fake_urlopen(req, timeout=20.0):
            ranges_seen.append(req.headers.get("Range"))
            if len(ranges_seen) == 1:
                return _FakeHTTPResponse([{"id": 1}, {"id": 2}])
            if len(ranges_seen) == 2:
                return _FakeHTTPResponse([{"id": 3}, {"id": 4}])
            return _FakeHTTPResponse([{"id": 5}])

        with (
            patch.dict(
                os.environ,
                {
                    "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co",
                    "SUPABASE_SECRET_KEY": "sb_secret_test",
                },
                clear=True,
            ),
            patch("backend.supabase_storage.urlopen", side_effect=fake_urlopen),
        ):
            rows = supabase_storage._rest_get_all("users", page_size=2, max_pages=10)
            self.assertEqual([r["id"] for r in rows], [1, 2, 3, 4, 5])
            self.assertEqual(ranges_seen, ["0-1", "2-3", "4-5"])

    def test_rest_get_all_stops_at_max_pages_to_prevent_infinite_loop(self):
        def fake_urlopen(req, timeout=20.0):
            return _FakeHTTPResponse([{"id": 1}, {"id": 2}])

        with (
            patch.dict(
                os.environ,
                {
                    "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co",
                    "SUPABASE_SECRET_KEY": "sb_secret_test",
                },
                clear=True,
            ),
            patch("backend.supabase_storage.urlopen", side_effect=fake_urlopen),
        ):
            with self.assertRaises(supabase_storage.SupabaseStorageError) as ctx:
                supabase_storage._rest_get_all("users", page_size=2, max_pages=3)
            self.assertIn("pagination safety limit", str(ctx.exception))

    def test_storage_upload_download_and_404_mapping(self):
        seen: list[tuple[str, str, str | None]] = []

        def fake_urlopen(req, timeout=30.0):
            seen.append((req.get_method(), req.full_url, req.headers.get("X-upsert")))
            if req.get_method() == "GET" and "missing404" in req.full_url:
                raise HTTPError(req.full_url, 404, "Not Found", None, BytesIO(b"{}"))
            if req.get_method() == "GET" and "missing400" in req.full_url:
                raise HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    None,
                    BytesIO(
                        b'{"statusCode":"404","error":"not_found","message":"Object not found","code":"NoSuchKey"}'
                    ),
                )
            if req.get_method() == "GET" and "bad400" in req.full_url:
                raise HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    None,
                    BytesIO(b'{"statusCode":"400","error":"invalid_request","message":"Malformed"}'),
                )
            if req.get_method() == "GET":
                return _FakeHTTPResponse(b"png-bytes")
            return _FakeHTTPResponse(b"{}")

        secret = "sb_secret_never_leak_storage"
        with (
            patch.dict(
                os.environ,
                {
                    "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co",
                    "SUPABASE_SECRET_KEY": secret,
                },
                clear=True,
            ),
            patch("backend.supabase_storage.urlopen", side_effect=fake_urlopen),
        ):
            supabase_storage.sb_upload_dataset_image("img.png", b"abc", "image/png")
            self.assertEqual(supabase_storage.sb_download_dataset_image("img.png"), b"png-bytes")
            self.assertEqual(
                supabase_storage.sb_download_synthetic_image("industrial_safety", "b1", "s1"),
                b"png-bytes",
            )
            with self.assertRaises(FileNotFoundError):
                supabase_storage.sb_download_dataset_image("missing404.png")
            with self.assertRaises(FileNotFoundError):
                supabase_storage.sb_download_dataset_image("missing400.webp")
            with self.assertRaises(supabase_storage.SupabaseStorageError) as ctx:
                supabase_storage.sb_download_dataset_image("bad400.png")
            self.assertIn("HTTP 400", str(ctx.exception))
            self.assertNotIn(secret, str(ctx.exception))

        self.assertEqual(seen[0][0], "POST")
        self.assertIn("/storage/v1/object/uploaded-images/img.png", seen[0][1])
        self.assertEqual(seen[0][2], "true")

    def test_save_synthetic_scene_deletes_uploaded_image_when_db_fails_and_preserves_db_error(self):
        calls: list[tuple[str, str]] = []

        def fake_urlopen(req, timeout=20.0):
            method = req.get_method()
            url = req.full_url
            calls.append((method, url))
            if method == "POST" and "/rest/v1/synthetic_scenes" in url:
                raise HTTPError(url, 500, "DB Error", None, BytesIO(b"{}"))
            if method == "DELETE" and "/storage/v1/object/synthetic-images/" in url:
                raise HTTPError(url, 500, "Cleanup Error", None, BytesIO(b"{}"))
            return _FakeHTTPResponse(b"{}")

        metadata = {
            "batch_id": "v3-seed-1-count-1-abcdef123456",
            "scene_id": "scene-0001",
            "image_family_name": "Industrial Safety",
            "application_scenario": "Workplace audits",
            "scene_type": "factory_floor",
            "safety_context": "Inspect PPE",
            "seed": 1,
            "image_filename": "scene-0001.png",
            "image_sha256": "abc",
            "questions": [],
        }
        with (
            patch.dict(
                os.environ,
                {
                    "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co",
                    "SUPABASE_SECRET_KEY": "sb_secret_test",
                },
                clear=True,
            ),
            patch("backend.supabase_storage.urlopen", side_effect=fake_urlopen),
        ):
            with self.assertRaises(supabase_storage.SupabaseStorageError) as ctx:
                supabase_storage.sb_save_synthetic_scene(
                    "industrial_safety", metadata, b"png-bytes", 3
                )
            self.assertIn("synthetic_scenes", str(ctx.exception))

        self.assertTrue(
            any(m == "DELETE" and "synthetic-images" in u for m, u in calls)
        )

    def test_append_only_review_history_only_inserts_new_entries(self):
        requests_seen: list[tuple[str, str, object]] = []

        def fake_urlopen(req, timeout=20.0):
            url = req.full_url
            method = req.get_method()
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            requests_seen.append((method, url, body))
            if method == "GET" and "synthetic_review_history" in url:
                return _FakeHTTPResponse([{"question_id": "q1"}])
            return _FakeHTTPResponse(b"")

        metadata_dict = {
            "batch_id": "v3-seed-1-count-1-abcdef123456",
            "scene_id": "scene-0001",
            "questions": [
                {
                    "question_id": "q1",
                    "reference_answer": "2",
                    "review_status": "approved",
                    "rejection_reason": None,
                    "review_history": [
                        {
                            "reviewer_id": "rev1",
                            "reviewed_at": "2026-12-06T10:00:00Z",
                            "decision": "rejected",
                            "notes": "Initial review notes that are long enough.",
                            "evidence_checked": False,
                            "rejection_reason": "Initial review notes that are long enough.",
                        },
                        {
                            "reviewer_id": "admin1",
                            "reviewed_at": "2026-12-06T10:05:00Z",
                            "decision": "approved",
                            "notes": "Verified against evidence objects carefully.",
                            "evidence_checked": True,
                            "rejection_reason": None,
                        },
                    ],
                }
            ],
        }
        with (
            patch.dict(
                os.environ,
                {
                    "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co",
                    "SUPABASE_SECRET_KEY": "sb_secret_test",
                },
                clear=True,
            ),
            patch("backend.supabase_storage.urlopen", side_effect=fake_urlopen),
        ):
            supabase_storage.sb_save_synthetic_scene_metadata(
                "industrial_safety", metadata_dict
            )

        post_history_calls = [
            call
            for call in requests_seen
            if call[0] == "POST" and "synthetic_review_history" in call[1]
        ]
        self.assertEqual(len(post_history_calls), 1)
        inserted_rows = post_history_calls[0][2]
        self.assertEqual(len(inserted_rows), 1)
        self.assertEqual(inserted_rows[0]["decision"], "approved")
        self.assertEqual(inserted_rows[0]["reviewer_id"], "admin1")

    def test_dataset_route_cleans_up_uploaded_image_when_db_write_fails(self):
        from PIL import Image

        buf = BytesIO()
        Image.new("RGB", (32, 32), color="red").save(buf, format="PNG")
        png_bytes = buf.getvalue()

        main.app.dependency_overrides[main.require_authenticated_user] = lambda: main.UserPublic(
            user_id="u1",
            username="admin",
            display_name="Admin",
            role="admin",
            active=True,
            created_at="2026-12-06T00:00:00Z",
        )
        self.addCleanup(main.app.dependency_overrides.clear)
        client = TestClient(main.app)

        analysis_payload = json.dumps(
            {
                "image_description": "A red square.",
                "questions": [
                    {"category": "Object identification", "question": "What is shown?"},
                    {"category": "Object counting", "question": "How many?"},
                    {"category": "Colors and attributes", "question": "What color?"},
                    {"category": "Spatial relationships", "question": "Where is it?"},
                    {"category": "Scene understanding", "question": "What scene?"},
                ],
                "answers": [
                    {"category": "Object identification", "question": "What is shown?", "answer": "Square"},
                    {"category": "Object counting", "question": "How many?", "answer": "1"},
                    {"category": "Colors and attributes", "question": "What color?", "answer": "Red"},
                    {"category": "Spatial relationships", "question": "Where is it?", "answer": "Center"},
                    {"category": "Scene understanding", "question": "What scene?", "answer": "Test"},
                ],
                "proposed_reference_answers": [],
            }
        )

        with (
            patch.dict(
                os.environ,
                {
                    "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co",
                    "SUPABASE_SECRET_KEY": "sb_secret_test",
                },
                clear=True,
            ),
            patch("backend.main.sb_read_dataset_records", return_value=[]),
            patch("backend.main.sb_upload_dataset_image") as mock_upload,
            patch(
                "backend.main.sb_upsert_dataset_records",
                side_effect=supabase_storage.SupabaseStorageError("DB write failed"),
            ),
            patch("backend.main.sb_delete_dataset_image") as mock_delete,
        ):
            resp = client.post(
                "/dataset",
                files={"image": ("test.png", png_bytes, "image/png")},
                data={"analysis": analysis_payload},
            )
        self.assertEqual(resp.status_code, 500)
        mock_upload.assert_called_once()
        mock_delete.assert_called_once()

    def test_auth_eval_and_benchmark_route_to_supabase_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            users_path = Path(tmp) / "users.json"
            runs_path = Path(tmp) / "runs.json"

            with (
                patch.dict(
                    os.environ,
                    {
                        "SUPABASE_URL": "https://ijwzboxhiaqoojxuktbw.supabase.co",
                        "SUPABASE_SECRET_KEY": "sb_secret_test",
                    },
                    clear=True,
                ),
                patch("backend.auth.sb_read_users", return_value=[]),
                patch("backend.synthetic_evaluation.sb_insert_synthetic_evaluation_run") as mock_insert,
                patch("backend.synthetic_evaluation.sb_read_synthetic_evaluation_runs", return_value=[]),
                patch("backend.supabase_storage._rest_request", return_value=[{"payload": {"ok": True}}]),
            ):
                self.assertEqual(auth.read_users(users_path), [])
                run = SyntheticEvaluationRun(
                    run_id="run-1",
                    created_at="2026-12-06T12:00:00Z",
                    dataset_family="industrial_safety",
                    configuration=SyntheticEvaluationConfig(
                        model_ids=["base_qwen"],
                        batch_ids=["b1"],
                        include_semantic_scoring=False,
                        approved_reference_count=1,
                        scene_count=1,
                    ),
                    semantic_judging_status="skipped",
                    semantic_judging_note="Skipped",
                    model_summaries=[],
                    question_comparisons=[],
                )
                append_synthetic_evaluation_run(runs_path, run)
                mock_insert.assert_called_once()
                self.assertEqual(read_synthetic_evaluation_runs(runs_path), [])
                self.assertEqual(supabase_storage.sb_read_benchmark_report("visionloop_benchmark_report"), {"ok": True})
                self.assertFalse(runs_path.exists())


if __name__ == "__main__":
    unittest.main()
