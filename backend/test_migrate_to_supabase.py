import hashlib
import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

os.environ.setdefault("GEMINI_API_KEY", "test-only")

from PIL import Image

from backend.auth import StoredSession, StoredUser, hash_password
from backend.migrate_to_supabase import (
    LocalPathsConfig,
    MigrationReport,
    _resolve_image_mime_type,
    main as migrate_main,
    run_migration,
)
from backend.synthetic_industrial_safety import (
    SyntheticGenerationRequest,
    SyntheticReferenceReviewRequest,
    generate_synthetic_dataset,
    load_synthetic_scene,
    review_synthetic_reference,
    save_synthetic_scene_metadata,
)
from backend.synthetic_road_traffic import (
    RoadTrafficGenerationRequest,
    generate_road_traffic_dataset,
)


def _png_bytes(color: str = "blue") -> bytes:
    buf = BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


class MigrateToSupabaseTests(unittest.TestCase):
    def _build_fixture_paths(self, root: Path) -> LocalPathsConfig:
        users_path = root / "users.json"
        sessions_path = root / "sessions.json"
        dataset_path = root / "ground_truth_dataset.json"
        evaluations_path = root / "evaluation_results.json"
        uploads_dir = root / "uploads"
        industrial_dir = root / "synthetic_industrial_safety"
        road_traffic_dir = root / "synthetic_road_traffic_safety"
        eval_runs_path = root / "synthetic_evaluation_runs.json"
        benchmark_report_path = root / "visionloop_benchmark_report.json"
        benchmark_comparison_path = root / "visionloop_base_lora_comparison.json"

        uploads_dir.mkdir(parents=True, exist_ok=True)
        img_bytes = _png_bytes("green")
        img_id = "11111111-1111-4111-8111-111111111111"
        (uploads_dir / f"{img_id}.png").write_bytes(img_bytes)

        user = StoredUser(
            user_id="u-1",
            username="admin",
            display_name="Admin",
            role="admin",
            active=True,
            password_hash=hash_password("StrongPass!123"),
            created_at="2026-12-06T00:00:00Z",
        )
        users_path.write_text(
            json.dumps([user.model_dump(mode="json")]), encoding="utf-8"
        )
        sess = StoredSession(
            token_hash="abc123",
            user_id="u-1",
            username="admin",
            created_at="2026-12-06T00:00:00Z",
            expires_at="2026-12-07T00:00:00Z",
        )
        sessions_path.write_text(
            json.dumps([sess.model_dump(mode="json")]), encoding="utf-8"
        )

        dataset_path.write_text(
            json.dumps(
                [
                    {
                        "image_id": img_id,
                        "idempotency_key": None,
                        "image_sha256": hashlib.sha256(img_bytes).hexdigest(),
                        "image_filename": "sample.png",
                        "stored_image_path": f"uploads/{img_id}.png",
                        "image_description": "Green square",
                        "questions": [
                            {
                                "category": "Object identification",
                                "question": "What?",
                                "ai_answer": "Square",
                                "proposed_reference_answer": "Square",
                                "reference_answer": "Square",
                                "verification_status": "verified",
                            }
                        ],
                        "created_at": "2026-12-06T00:00:00Z",
                    }
                ]
            ),
            encoding="utf-8",
        )
        evaluations_path.write_text("[]", encoding="utf-8")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-only"}, clear=True):
            batch = generate_synthetic_dataset(
                SyntheticGenerationRequest(count=1, seed=42), industrial_dir
            )
            scene = load_synthetic_scene(
                industrial_dir, batch.batch_id, batch.scenes[0].metadata.scene_id
            )
            reviewed = review_synthetic_reference(
                scene,
                scene.questions[0].question_id,
                SyntheticReferenceReviewRequest(
                    decision="approve",
                    reviewer_id="admin",
                    notes="Verified against visible scene objects.",
                    evidence_checked=True,
                ),
            )
            save_synthetic_scene_metadata(industrial_dir, reviewed)

            generate_road_traffic_dataset(
                RoadTrafficGenerationRequest(count=1, seed=7), road_traffic_dir
            )

        eval_runs_path.write_text("[]", encoding="utf-8")
        benchmark_report_path.write_text('{"project":"VisionLoop AI"}', encoding="utf-8")
        benchmark_comparison_path.write_text("[]", encoding="utf-8")

        return LocalPathsConfig(
            users_path=users_path,
            sessions_path=sessions_path,
            dataset_path=dataset_path,
            evaluations_path=evaluations_path,
            uploads_dir=uploads_dir,
            industrial_dir=industrial_dir,
            road_traffic_dir=road_traffic_dir,
            eval_runs_path=eval_runs_path,
            benchmark_report_path=benchmark_report_path,
            benchmark_comparison_path=benchmark_comparison_path,
        )

    def test_dry_run_validates_inventory_without_network_or_source_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._build_fixture_paths(Path(tmp))
            with patch("backend.supabase_storage.urlopen") as mock_open:
                report = run_migration(dry_run=True, paths=cfg)

            mock_open.assert_not_called()
            self.assertTrue(report.dry_run)
            self.assertTrue(report.ok)
            self.assertEqual(report.source_counts["users"], 1)
            self.assertEqual(report.source_counts["synthetic_scenes"], 2)
            self.assertEqual(report.source_counts["synthetic_review_history"], 1)
            self.assertEqual(report.source_counts["benchmark_reports"], 2)

    def test_execute_is_idempotent_and_protects_mismatched_storage_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._build_fixture_paths(Path(tmp))
            storage_objects: dict[tuple[str, str], bytes] = {}
            storage_post_calls: list[tuple[str, str]] = []
            rest_tables: dict[str, list[dict]] = {
                "users": [],
                "sessions": [],
                "dataset_records": [],
                "dataset_evaluations": [],
                "synthetic_scenes": [],
                "synthetic_questions": [],
                "synthetic_review_history": [],
                "synthetic_evaluation_runs": [],
                "benchmark_reports": [],
            }

            class FakeResp:
                def __init__(self, body: bytes):
                    self._body = body

                def read(self):
                    return self._body

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            def fake_urlopen(req, timeout=20.0):
                method = req.get_method()
                url = req.full_url
                if "/storage/v1/object/" in url:
                    tail = url.split("/storage/v1/object/", 1)[1]
                    bucket, obj_path = tail.split("/", 1)
                    if method == "GET":
                        if (bucket, obj_path) not in storage_objects:
                            raise HTTPError(url, 404, "Not Found", None, BytesIO(b"{}"))
                        return FakeResp(storage_objects[(bucket, obj_path)])
                    if method == "POST":
                        storage_post_calls.append((bucket, obj_path))
                        storage_objects[(bucket, obj_path)] = req.data or b""
                        return FakeResp(b"{}")

                table = url.split("/rest/v1/", 1)[1].split("?", 1)[0]
                if method == "GET":
                    return FakeResp(json.dumps(rest_tables[table]).encode("utf-8"))
                if method == "POST":
                    rows = json.loads((req.data or b"[]").decode("utf-8"))
                    if table == "users":
                        existing_ids = {r["user_id"]: r for r in rest_tables[table]}
                        for r in rows:
                            existing_ids[r["user_id"]] = r
                        rest_tables[table] = list(existing_ids.values())
                    elif table == "sessions":
                        existing_hashes = {r["token_hash"]: r for r in rest_tables[table]}
                        for r in rows:
                            existing_hashes[r["token_hash"]] = r
                        rest_tables[table] = list(existing_hashes.values())
                    elif table == "synthetic_review_history":
                        rest_tables[table].extend(rows)
                    else:
                        rest_tables[table] = rows if len(rows) > len(rest_tables[table]) else rest_tables[table]
                        if table in ("synthetic_scenes", "synthetic_questions") and len(rest_tables[table]) < 2:
                            rest_tables[table].extend(rows)
                    return FakeResp(b"")
                if method == "PATCH":
                    return FakeResp(b"")
                raise AssertionError(f"Unexpected {method} {url}")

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
                first = run_migration(dry_run=False, paths=cfg)
                self.assertTrue(first.ok)
                self.assertEqual(first.images_uploaded, 3)
                self.assertEqual(first.images_verified, 3)
                self.assertEqual(len(storage_post_calls), 3)

                # Retry: existing objects with matching SHA-256 are skipped, not re-uploaded
                storage_post_calls.clear()
                second = run_migration(dry_run=False, paths=cfg)
                self.assertTrue(second.ok)
                self.assertEqual(second.images_uploaded, 0)
                self.assertEqual(second.images_skipped_existing, 3)
                self.assertEqual(storage_post_calls, [])
                self.assertEqual(second.destination_counts["users"], 1)
                self.assertEqual(second.destination_counts["sessions"], 1)

                # Corrupt one destination object: must report checksum mismatch and NOT overwrite
                corrupt_key = next(k for k in storage_objects if k[0] == "uploaded-images")
                storage_objects[corrupt_key] = b"corrupted-different-bytes"
                third = run_migration(dry_run=False, paths=cfg)
                self.assertFalse(third.ok)
                self.assertEqual(len(third.checksum_mismatches), 1)
                self.assertEqual(storage_objects[corrupt_key], b"corrupted-different-bytes")

    def test_cli_flag_combinations_require_both_execute_and_confirm(self):
        with patch("backend.migrate_to_supabase.run_migration") as mock_run:
            mock_run.return_value = MigrationReport(dry_run=True)

            # 1. No flags -> dry_run=True
            self.assertEqual(migrate_main([]), 0)
            self.assertTrue(mock_run.call_args.kwargs["dry_run"])

            # 2. --confirm alone -> dry_run=True (must not enable writes)
            self.assertEqual(migrate_main(["--confirm"]), 0)
            self.assertTrue(mock_run.call_args.kwargs["dry_run"])

            # 3. --execute without --confirm -> exits 2 without calling run_migration
            mock_run.reset_mock()
            self.assertEqual(migrate_main(["--execute"]), 2)
            mock_run.assert_not_called()

            # 4. --execute AND --confirm -> dry_run=False
            self.assertEqual(migrate_main(["--execute", "--confirm"]), 0)
            self.assertFalse(mock_run.call_args.kwargs["dry_run"])

    def test_explicit_image_mime_types_for_all_supported_extensions(self):
        self.assertEqual(_resolve_image_mime_type(Path("photo.webp")), "image/webp")
        self.assertEqual(_resolve_image_mime_type(Path("photo.WEBP")), "image/webp")
        self.assertEqual(_resolve_image_mime_type(Path("photo.png")), "image/png")
        self.assertEqual(_resolve_image_mime_type(Path("photo.jpg")), "image/jpeg")
        self.assertEqual(_resolve_image_mime_type(Path("photo.jpeg")), "image/jpeg")


if __name__ == "__main__":
    unittest.main()
