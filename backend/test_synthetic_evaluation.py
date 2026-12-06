import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

os.environ.setdefault("GEMINI_API_KEY", "test-only")

from fastapi.testclient import TestClient

from backend import main
from backend.auth import UserPublic
from backend.synthetic_evaluation import (
    ModelAdapterStatus,
    ModelInferenceError,
    OllamaMultimodalAdapter,
    RemoteLoRAMultimodalAdapter,
    SyntheticEvaluationRunRequest,
    map_synthetic_question_to_lora_category,
    normalize_synthetic_answer,
    parse_ollama_batch_answers,
    run_synthetic_evaluation,
)
from backend.synthetic_industrial_safety import (
    SyntheticGenerationRequest,
    SyntheticReferenceReviewRequest,
    generate_synthetic_dataset,
    review_synthetic_reference,
    save_synthetic_scene_metadata,
)


class _FakeHttpResponse:
    def __init__(self, payload: dict):
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _RecordingAdapter:
    def __init__(
        self,
        *,
        model_id: str,
        model_name: str,
        available: bool = True,
        answers: dict[str, str] | None = None,
        error: str | None = None,
    ):
        self.model_id = model_id
        self.model_name = model_name
        self.provider = "mock"
        self.provider_model = model_id
        self._available = available
        self._answers = answers or {}
        self._error = error
        self.seen_question_ids: list[str] = []

    def check_availability(self) -> ModelAdapterStatus:
        return ModelAdapterStatus(
            model_id=self.model_id,
            model_name=self.model_name,
            provider=self.provider,
            provider_model=self.provider_model,
            available=self._available,
            error=self._error,
        )

    def answer_questions(self, image_bytes: bytes, questions):
        if not self._available:
            raise ModelInferenceError(self._error or "unavailable")
        self.seen_question_ids.extend(item.question.question_id for item in questions)
        return {
            item.question.question_id: self._answers[item.question.question_id]
            for item in questions
        }


class SyntheticEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.synthetic_dir = Path(self.temp_dir.name) / "synthetic"
        self.runs_path = Path(self.temp_dir.name) / "synthetic_evaluation_runs.json"
        test_admin = UserPublic(
            user_id="test-admin",
            username="__test_override__",
            display_name="Test Admin",
            role="admin",
            active=True,
            created_at=datetime.now(timezone.utc),
        )
        main.app.dependency_overrides[main.require_admin] = lambda: test_admin
        main.app.dependency_overrides[main.require_reviewer] = lambda: test_admin
        self.addCleanup(main.app.dependency_overrides.clear)

    def _create_scene_with_mixed_reviews(self):
        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=2026),
            self.synthetic_dir,
        )
        metadata = batch.scenes[0].metadata
        approved_q1 = metadata.questions[0]
        approved_q2 = metadata.questions[1]
        rejected_q3 = metadata.questions[2]
        pending_q4 = metadata.questions[3]

        metadata = review_synthetic_reference(
            metadata,
            approved_q1.question_id,
            SyntheticReferenceReviewRequest(
                decision="approve",
                reviewer_id="qa-1",
                notes="Checked worker count directly against the scene image.",
                evidence_checked=True,
            ),
        )
        metadata = review_synthetic_reference(
            metadata,
            approved_q2.question_id,
            SyntheticReferenceReviewRequest(
                decision="approve",
                reviewer_id="qa-1",
                notes="Checked hard hat count directly against visible workers.",
                evidence_checked=True,
            ),
        )
        metadata = review_synthetic_reference(
            metadata,
            rejected_q3.question_id,
            SyntheticReferenceReviewRequest(
                decision="reject",
                reviewer_id="qa-2",
                notes="Rejected for testing exclusion from model evaluation.",
                evidence_checked=False,
            ),
        )
        save_synthetic_scene_metadata(self.synthetic_dir, metadata)
        return metadata, approved_q1, approved_q2, rejected_q3, pending_q4

    def test_ollama_adapter_availability_and_inference_error_handling(self):
        adapter = OllamaMultimodalAdapter(
            model_id="base_qwen",
            model_name="Base Qwen",
            ollama_model="qwen2.5vl:7b",
            base_url="http://127.0.0.1:11434",
        )
        with patch(
            "backend.synthetic_evaluation.urlopen",
            return_value=_FakeHttpResponse({"models": [{"name": "qwen2.5vl:7b"}]}),
        ):
            status = adapter.check_availability()
            self.assertTrue(status.available)

        with patch(
            "backend.synthetic_evaluation.urlopen",
            side_effect=HTTPError("http://127.0.0.1:11434/api/chat", 404, "Not Found", {}, io.BytesIO(b"")),
        ):
            metadata, approved_q1, *_ = self._create_scene_with_mixed_reviews()
            from backend.synthetic_industrial_safety import list_approved_synthetic_references

            refs = list_approved_synthetic_references(self.synthetic_dir)
            with self.assertRaises(ModelInferenceError):
                adapter.answer_questions(b"png", [refs[0]])

    def test_lora_adapter_reports_unavailable_without_endpoint(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VISIONLOOP_LORA_ENDPOINT", None)
            adapter = RemoteLoRAMultimodalAdapter()
            status = adapter.check_availability()
            self.assertFalse(status.available)
            self.assertIn("VISIONLOOP_LORA_ENDPOINT", status.error or "")

    def test_excludes_pending_and_rejected_references_and_scores_models(self):
        metadata, q1, q2, q3, q4 = self._create_scene_with_mixed_reviews()
        # q1 exact match ("1" == "1"), q2 normalized match ("1." vs "1")
        good_adapter = _RecordingAdapter(
            model_id="base_qwen",
            model_name="Base Qwen",
            answers={
                q1.question_id: q1.reference_answer,
                q2.question_id: f" {q2.reference_answer}. ",
            },
        )
        unavailable_adapter = _RecordingAdapter(
            model_id="lora_qwen",
            model_name="LoRA Qwen",
            available=False,
            error="Remote LoRA endpoint not configured.",
        )

        def fake_judge(items, evaluator_model="qwen2.5vl:7b"):
            return [(95, "CORRECT", "Matches approved reference.") for _ in items]

        run = run_synthetic_evaluation(
            SyntheticEvaluationRunRequest(
                model_ids=["base_qwen", "lora_qwen"],
                include_semantic_scoring=True,
            ),
            self.synthetic_dir,
            registry={"base_qwen": good_adapter, "lora_qwen": unavailable_adapter},
            semantic_judge=fake_judge,
        )

        # Only approved questions (q1, q2) were exposed to the model; q3 (rejected) and q4 (pending) were excluded.
        self.assertEqual(good_adapter.seen_question_ids, [q1.question_id, q2.question_id])
        self.assertNotIn(q3.question_id, good_adapter.seen_question_ids)
        self.assertNotIn(q4.question_id, good_adapter.seen_question_ids)
        self.assertEqual(run.configuration.approved_reference_count, 2)

        base_summary = run.model_summaries[0]
        self.assertEqual(base_summary.status, "completed")
        self.assertEqual(base_summary.exact_match_count, 1)
        self.assertEqual(base_summary.exact_accuracy, 0.5)
        self.assertEqual(base_summary.normalized_match_count, 2)
        self.assertEqual(base_summary.normalized_accuracy, 1.0)
        self.assertEqual(base_summary.semantic_average_score, 95.0)

        lora_summary = run.model_summaries[1]
        self.assertEqual(lora_summary.status, "unavailable")
        self.assertEqual(lora_summary.error_count, 2)
        self.assertEqual(len(lora_summary.error_analysis), 2)

    def test_normalization_and_semantic_judge_failure_safety(self):
        self.assertEqual(normalize_synthetic_answer("  Left, Right! "), "left right")
        metadata, q1, q2, *_ = self._create_scene_with_mixed_reviews()
        adapter = _RecordingAdapter(
            model_id="base_qwen",
            model_name="Base Qwen",
            answers={
                q1.question_id: q1.reference_answer,
                q2.question_id: "999",
            },
        )

        def failing_judge(items, evaluator_model="qwen2.5vl:7b"):
            raise ModelInferenceError("Judge offline")

        run = run_synthetic_evaluation(
            SyntheticEvaluationRunRequest(model_ids=["base_qwen"], include_semantic_scoring=True),
            self.synthetic_dir,
            registry={"base_qwen": adapter},
            semantic_judge=failing_judge,
        )
        self.assertEqual(run.semantic_judging_status, "error")
        summary = run.model_summaries[0]
        self.assertEqual(summary.normalized_match_count, 1)
        self.assertEqual(summary.incorrect_count, 1)
        self.assertEqual(len(summary.error_analysis), 1)
        self.assertEqual(summary.error_analysis[0].question_id, q2.question_id)

    def test_evaluation_api_requires_approved_refs_and_preserves_run_history(self):
        synth_patcher = patch.object(main, "SYNTHETIC_DATASET_DIRECTORY", self.synthetic_dir)
        runs_patcher = patch.object(main, "SYNTHETIC_EVALUATION_RUNS_PATH", self.runs_path)
        synth_patcher.start()
        runs_patcher.start()
        self.addCleanup(synth_patcher.stop)
        self.addCleanup(runs_patcher.stop)

        client = TestClient(main.app)

        models_resp = client.get("/synthetic-evaluations/models")
        self.assertEqual(models_resp.status_code, 200)
        self.assertGreaterEqual(len(models_resp.json()), 2)

        # No approved references yet -> 400
        empty_resp = client.post(
            "/synthetic-evaluations/runs",
            json={"model_ids": ["base_qwen"], "include_semantic_scoring": False},
        )
        self.assertEqual(empty_resp.status_code, 400)

        metadata, q1, q2, *_ = self._create_scene_with_mixed_reviews()
        mock_adapter = _RecordingAdapter(
            model_id="base_qwen",
            model_name="Base Qwen",
            answers={q1.question_id: q1.reference_answer, q2.question_id: q2.reference_answer},
        )
        with patch(
            "backend.synthetic_evaluation.default_model_adapter_registry",
            return_value={"base_qwen": mock_adapter},
        ):
            r1 = client.post(
                "/synthetic-evaluations/runs",
                json={"model_ids": ["base_qwen"], "include_semantic_scoring": False},
            )
            r2 = client.post(
                "/synthetic-evaluations/runs",
                json={"model_ids": ["base_qwen"], "include_semantic_scoring": False},
            )

        self.assertEqual(r1.status_code, 201)
        self.assertEqual(r2.status_code, 201)
        run1_id = r1.json()["run_id"]
        run2_id = r2.json()["run_id"]
        self.assertNotEqual(run1_id, run2_id)

        runs_list = client.get("/synthetic-evaluations/runs").json()
        self.assertEqual([item["run_id"] for item in runs_list], [run2_id, run1_id])

        fetched = client.get(f"/synthetic-evaluations/runs/{run1_id}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["run_id"], run1_id)

        missing = client.get("/synthetic-evaluations/runs/does-not-exist")
        self.assertEqual(missing.status_code, 404)

    def test_ai_verify_reference_is_advisory_only_and_handles_outcomes_safely(self):
        synth_patcher = patch.object(main, "SYNTHETIC_DATASET_DIRECTORY", self.synthetic_dir)
        synth_patcher.start()
        self.addCleanup(synth_patcher.stop)

        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=2026),
            self.synthetic_dir,
        )
        metadata = batch.scenes[0].metadata
        pending_q = metadata.questions[0]
        client = TestClient(main.app)
        url = (
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/"
            f"{metadata.scene_id}/questions/{pending_q.question_id}/ai-verify"
        )

        # 1. Match -> Approve recommendation, Not calibrated confidence, review_status stays pending
        with patch(
            "backend.synthetic_evaluation.urlopen",
            return_value=_FakeHttpResponse(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": pending_q.reference_answer,
                                "evidence_explanation": "One worker is clearly visible in the center.",
                                "uncertain": False,
                            }
                        )
                    }
                }
            ),
        ):
            match_resp = client.post(url)
        self.assertEqual(match_resp.status_code, 200)
        match_body = match_resp.json()
        self.assertEqual(match_body["match_status"], "match")
        self.assertEqual(match_body["recommendation"], "Approve")
        self.assertEqual(match_body["confidence"], "Not calibrated")
        self.assertTrue(match_body["advisory_only"])

        # Verify on-disk metadata was NOT modified (still pending, no review_history)
        scene_after = client.get(
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/{metadata.scene_id}"
        ).json()
        q_after = next(
            q for q in scene_after["questions"] if q["question_id"] == pending_q.question_id
        )
        self.assertEqual(q_after["review_status"], "pending")
        self.assertEqual(q_after["review_history"], [])

        # 2. Mismatch -> Reject recommendation
        with patch(
            "backend.synthetic_evaluation.urlopen",
            return_value=_FakeHttpResponse(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "99",
                                "evidence_explanation": "Different count observed.",
                                "uncertain": False,
                            }
                        )
                    }
                }
            ),
        ):
            mismatch_resp = client.post(url)
        self.assertEqual(mismatch_resp.status_code, 200)
        self.assertEqual(mismatch_resp.json()["match_status"], "mismatch")
        self.assertEqual(mismatch_resp.json()["recommendation"], "Reject")

        # 3. Uncertain -> Needs Human Review
        with patch(
            "backend.synthetic_evaluation.urlopen",
            return_value=_FakeHttpResponse(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "unknown",
                                "evidence_explanation": "Region is occluded.",
                                "uncertain": True,
                            }
                        )
                    }
                }
            ),
        ):
            uncertain_resp = client.post(url)
        self.assertEqual(uncertain_resp.status_code, 200)
        self.assertEqual(uncertain_resp.json()["match_status"], "uncertain")
        self.assertEqual(uncertain_resp.json()["recommendation"], "Needs Human Review")

        # 4. Malformed JSON -> 503
        with patch(
            "backend.synthetic_evaluation.urlopen",
            return_value=_FakeHttpResponse({"message": {"content": "{not-json"}}),
        ):
            bad_json_resp = client.post(url)
        self.assertEqual(bad_json_resp.status_code, 503)

        # 5. Missing question -> 404
        missing_q_resp = client.post(
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/"
            f"{metadata.scene_id}/questions/nonexistent-q/ai-verify"
        )
        self.assertEqual(missing_q_resp.status_code, 404)

        # 6. Missing image -> 404
        (self.synthetic_dir / metadata.batch_id / metadata.image_filename).unlink()
        missing_img_resp = client.post(url)
        self.assertEqual(missing_img_resp.status_code, 404)

    def test_cross_batch_same_question_ids_do_not_collide_in_evaluation(self):
        # Generate two distinct batches that both produce scene-0000 / scene-0000-q-001
        b1 = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=2026),
            self.synthetic_dir,
        )
        b2 = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=2027),
            self.synthetic_dir,
        )
        m1 = b1.scenes[0].metadata
        m2 = b2.scenes[0].metadata
        self.assertEqual(m1.questions[0].question_id, m2.questions[0].question_id)

        for m in (m1, m2):
            updated = review_synthetic_reference(
                m,
                m.questions[0].question_id,
                SyntheticReferenceReviewRequest(
                    decision="approve",
                    reviewer_id="qa-cross",
                    notes="Approved for cross-batch isolation regression test.",
                    evidence_checked=True,
                ),
            )
            save_synthetic_scene_metadata(self.synthetic_dir, updated)

        class _BatchSpecificAdapter:
            model_id = "base_qwen"
            model_name = "Base Qwen"
            provider = "mock"
            provider_model = "mock"

            def check_availability(self):
                return ModelAdapterStatus(
                    model_id="base_qwen",
                    model_name="Base Qwen",
                    provider="mock",
                    provider_model="mock",
                    available=True,
                )

            def answer_questions(self, image_bytes: bytes, questions):
                ref = questions[0]
                # Correct for batch 1, wrong for batch 2
                if ref.batch_id == m1.batch_id:
                    return {ref.question.question_id: ref.question.reference_answer}
                return {ref.question.question_id: "999"}

        run = run_synthetic_evaluation(
            SyntheticEvaluationRunRequest(model_ids=["base_qwen"], include_semantic_scoring=False),
            self.synthetic_dir,
            registry={"base_qwen": _BatchSpecificAdapter()},
        )
        self.assertEqual(len(run.question_comparisons), 2)
        by_batch = {item.batch_id: item for item in run.question_comparisons}
        self.assertEqual(by_batch[m1.batch_id].model_results["base_qwen"].verdict, "CORRECT")
        self.assertEqual(by_batch[m2.batch_id].model_results["base_qwen"].verdict, "INCORRECT")
        self.assertEqual(run.model_summaries[0].normalized_match_count, 1)
        self.assertEqual(run.model_summaries[0].incorrect_count, 1)

    def test_remote_lora_adapter_maps_categories_and_preserves_question_ids(self):
        metadata, q1, q2, *_ = self._create_scene_with_mixed_reviews()
        from backend.synthetic_industrial_safety import list_approved_synthetic_references

        refs = list_approved_synthetic_references(self.synthetic_dir)
        self.assertEqual(map_synthetic_question_to_lora_category(q1), "Object counting")
        self.assertEqual(map_synthetic_question_to_lora_category(q2), "Object counting")

        # Also verify spatial and hazard-identification mapping
        spatial_q = metadata.questions[5]
        self.assertEqual(
            map_synthetic_question_to_lora_category(spatial_q),
            "Spatial relationships",
        )

        captured_payloads = []

        def fake_urlopen(req, timeout=120.0):
            body = json.loads(req.data.decode("utf-8"))
            captured_payloads.append(body)
            return _FakeHttpResponse(
                {
                    "answers": [
                        {
                            "question_id": q["question_id"],
                            "category": q["category"],
                            "answer": refs[idx].question.reference_answer,
                        }
                        for idx, q in enumerate(body["questions"])
                    ]
                }
            )

        with patch.dict(
            os.environ,
            {
                "VISIONLOOP_LORA_ENDPOINT": "https://example.invalid/infer",
                "VISIONLOOP_LORA_API_KEY": "test-key",
            },
            clear=False,
        ):
            adapter = RemoteLoRAMultimodalAdapter()
            with patch("backend.synthetic_evaluation.urlopen", side_effect=fake_urlopen):
                answers = adapter.answer_questions(b"png-bytes", refs)

        self.assertEqual(len(captured_payloads), 1)
        sent_questions = captured_payloads[0]["questions"]
        self.assertEqual(
            [item["question_id"] for item in sent_questions],
            [q1.question_id, q2.question_id],
        )
        self.assertEqual(
            [item["category"] for item in sent_questions],
            ["Object counting", "Object counting"],
        )
        self.assertEqual(
            answers,
            {
                q1.question_id: q1.reference_answer,
                q2.question_id: q2.reference_answer,
            },
        )

            # Missing question_id in response must raise ModelInferenceError
        with patch.dict(
            os.environ,
            {"VISIONLOOP_LORA_ENDPOINT": "https://example.invalid/infer"},
            clear=False,
        ):
            adapter = RemoteLoRAMultimodalAdapter()
            with patch(
                "backend.synthetic_evaluation.urlopen",
                return_value=_FakeHttpResponse(
                    {"answers": [{"category": "Object counting", "answer": "1"}]}
                ),
            ):
                with self.assertRaises(ModelInferenceError):
                    adapter.answer_questions(b"png-bytes", refs)

    def test_ollama_batch_parser_handles_fences_prose_and_rejects_bad_ids(self):
        expected = ["q-1", "q-2"]

        # Valid JSON with numeric answer and extra ignored keys
        self.assertEqual(
            parse_ollama_batch_answers(
                json.dumps(
                    {
                        "answers": [
                            {"question_id": "q-1", "category": "workers", "answer": 2},
                            {"question_id": "q-2", "answer": "left"},
                        ]
                    }
                ),
                expected,
            ),
            {"q-1": "2", "q-2": "left"},
        )

        # Markdown fenced JSON
        fenced = '```json\n{"answers": [{"question_id": "q-1", "answer": "1"}, {"question_id": "q-2", "answer": "none"}]}\n```'
        self.assertEqual(
            parse_ollama_batch_answers(fenced, expected),
            {"q-1": "1", "q-2": "none"},
        )

        # Surrounding explanatory text
        wrapped = (
            'Here is the inspection output:\n'
            '{"answers": [{"question_id": "q-1", "answer": "0"}, {"question_id": "q-2", "answer": "right"}]}\n'
            'Hope this helps.'
        )
        self.assertEqual(
            parse_ollama_batch_answers(wrapped, expected),
            {"q-1": "0", "q-2": "right"},
        )

        # Top-level list variation
        self.assertEqual(
            parse_ollama_batch_answers(
                '[{"question_id": "q-1", "answer": "1"}, {"question_id": "q-2", "answer": "2"}]',
                expected,
            ),
            {"q-1": "1", "q-2": "2"},
        )

        # Malformed JSON
        with self.assertRaises(ValueError):
            parse_ollama_batch_answers("not json at all", expected)

        # Missing question_id
        with self.assertRaises(ValueError):
            parse_ollama_batch_answers(
                '{"answers": [{"question_id": "q-1", "answer": "1"}]}',
                expected,
            )

        # Duplicate question_id
        with self.assertRaises(ValueError):
            parse_ollama_batch_answers(
                '{"answers": [{"question_id": "q-1", "answer": "1"}, {"question_id": "q-1", "answer": "2"}]}',
                expected,
            )

        # Empty answer
        with self.assertRaises(ValueError):
            parse_ollama_batch_answers(
                '{"answers": [{"question_id": "q-1", "answer": "   "}, {"question_id": "q-2", "answer": "1"}]}',
                expected,
            )

    def test_ollama_adapter_retries_malformed_json_once_and_stops_on_exhaustion(self):
        metadata, q1, q2, *_ = self._create_scene_with_mixed_reviews()
        from backend.synthetic_industrial_safety import list_approved_synthetic_references

        refs = list_approved_synthetic_references(self.synthetic_dir)
        adapter = OllamaMultimodalAdapter(
            model_id="base_qwen",
            model_name="Base Qwen",
            ollama_model="qwen2.5vl:7b",
            base_url="http://127.0.0.1:11434",
            max_parse_retries=1,
        )

        # Attempt 1 malformed, Attempt 2 valid fenced JSON -> succeeds
        responses = [
            _FakeHttpResponse({"message": {"content": "{broken json"}}),
            _FakeHttpResponse(
                {
                    "message": {
                        "content": (
                            "```json\n"
                            + json.dumps(
                                {
                                    "answers": [
                                        {"question_id": q1.question_id, "answer": "1"},
                                        {"question_id": q2.question_id, "answer": "1"},
                                    ]
                                }
                            )
                            + "\n```"
                        )
                    }
                }
            ),
        ]
        with patch("backend.synthetic_evaluation.urlopen", side_effect=responses) as mock_open:
            result = adapter.answer_questions(b"png", refs)
        self.assertEqual(mock_open.call_count, 2)
        self.assertEqual(result, {q1.question_id: "1", q2.question_id: "1"})

        # Both attempts malformed -> raises ModelInferenceError after exactly 2 calls
        bad_responses = [
            _FakeHttpResponse({"message": {"content": "invalid"}}),
            _FakeHttpResponse({"message": {"content": "still invalid"}}),
        ]
        with patch("backend.synthetic_evaluation.urlopen", side_effect=bad_responses) as mock_open:
            with self.assertRaises(ModelInferenceError):
                adapter.answer_questions(b"png", refs)
        self.assertEqual(mock_open.call_count, 2)

    def test_evaluation_family_isolation_and_malformed_json_stays_error(self):
        from backend.synthetic_road_traffic import (
            RoadTrafficGenerationRequest,
            generate_road_traffic_dataset,
            save_road_traffic_scene_metadata,
        )

        road_dir = Path(self.temp_dir.name) / "road_traffic"
        ind_meta, ind_q1, *_ = self._create_scene_with_mixed_reviews()

        road_batch = generate_road_traffic_dataset(
            RoadTrafficGenerationRequest(count=1, seed=2026),
            road_dir,
        )
        road_meta = road_batch.scenes[0].metadata
        road_q1 = road_meta.questions[0]
        road_meta = review_synthetic_reference(
            road_meta,
            road_q1.question_id,
            SyntheticReferenceReviewRequest(
                decision="approve",
                reviewer_id="qa-road",
                notes="Approved road traffic vehicle count for family isolation test.",
                evidence_checked=True,
            ),
        )
        save_road_traffic_scene_metadata(road_dir, road_meta)

        synth_patch = patch.object(main, "SYNTHETIC_DATASET_DIRECTORY", self.synthetic_dir)
        road_patch = patch.object(main, "ROAD_TRAFFIC_DATASET_DIRECTORY", road_dir)
        runs_patch = patch.object(main, "SYNTHETIC_EVALUATION_RUNS_PATH", self.runs_path)
        synth_patch.start()
        road_patch.start()
        runs_patch.start()
        self.addCleanup(synth_patch.stop)
        self.addCleanup(road_patch.stop)
        self.addCleanup(runs_patch.stop)

        client = TestClient(main.app)

        # Passing an industrial_safety batch_id with dataset_family="road_traffic_safety" must 400
        mismatch_resp = client.post(
            "/synthetic-evaluations/runs",
            json={
                "dataset_family": "road_traffic_safety",
                "model_ids": ["base_qwen"],
                "batch_ids": [ind_meta.batch_id],
                "include_semantic_scoring": False,
            },
        )
        self.assertEqual(mismatch_resp.status_code, 400)

        # Exhausting Ollama JSON parse retries must record verdict="ERROR" and 0 accuracy
        failing_adapter = OllamaMultimodalAdapter(
            model_id="base_qwen",
            model_name="Base Qwen",
            ollama_model="qwen2.5vl:7b",
            base_url="http://127.0.0.1:11434",
            max_parse_retries=1,
        )
        with patch(
            "backend.synthetic_evaluation.default_model_adapter_registry",
            return_value={"base_qwen": failing_adapter},
        ), patch(
            "backend.synthetic_evaluation.urlopen",
            side_effect=[
                _FakeHttpResponse({"models": [{"name": "qwen2.5vl:7b"}]}),
                _FakeHttpResponse({"message": {"content": "{bad"}}),
                _FakeHttpResponse({"message": {"content": "{still-bad"}}),
            ],
        ):
            eval_resp = client.post(
                "/synthetic-evaluations/runs",
                json={
                    "dataset_family": "road_traffic_safety",
                    "model_ids": ["base_qwen"],
                    "include_semantic_scoring": False,
                },
            )
        self.assertEqual(eval_resp.status_code, 201)
        body = eval_resp.json()
        self.assertEqual(body["dataset_family"], "road_traffic_safety")
        self.assertEqual(body["question_comparisons"][0]["question"], road_q1.question)
        self.assertNotEqual(body["question_comparisons"][0]["question"], ind_q1.question)
        self.assertEqual(
            body["question_comparisons"][0]["model_results"]["base_qwen"]["verdict"],
            "ERROR",
        )
        self.assertEqual(body["model_summaries"][0]["exact_match_count"], 0)
        self.assertEqual(body["model_summaries"][0]["normalized_match_count"], 0)
        self.assertEqual(body["model_summaries"][0]["error_count"], 1)


if __name__ == "__main__":
    unittest.main()
