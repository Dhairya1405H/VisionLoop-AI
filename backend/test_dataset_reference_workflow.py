import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

os.environ["GEMINI_API_KEY"] = "test-only"

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from PIL import Image

from backend import main


class DatasetReferenceWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        storage_directory = Path(self.temporary_directory.name)
        self.dataset_path = storage_directory / "ground_truth_dataset.json"
        self.uploads_directory = storage_directory / "uploads"
        self.evaluations_path = storage_directory / "evaluation_results.json"
        self.dataset_patcher = patch.object(main, "DATASET_STORAGE_PATH", self.dataset_path)
        self.uploads_patcher = patch.object(main, "UPLOADS_DIRECTORY", self.uploads_directory)
        self.evaluations_patcher = patch.object(
            main, "EVALUATION_STORAGE_PATH", self.evaluations_path
        )
        self.dataset_patcher.start()
        self.uploads_patcher.start()
        self.evaluations_patcher.start()
        self.addCleanup(self.dataset_patcher.stop)
        self.addCleanup(self.uploads_patcher.stop)
        self.addCleanup(self.evaluations_patcher.stop)

        self.categories = [
            label for _, label in main.IMAGE_QUESTION_CATEGORIES
        ]
        image_buffer = BytesIO()
        Image.new("RGB", (4, 4), color="blue").save(image_buffer, format="PNG")
        self.image_bytes = image_buffer.getvalue()
        self.client = TestClient(main.app)
        self.evaluations_path.write_text("[]", encoding="utf-8")
        self.evaluations_before = self.evaluations_path.read_bytes()

    def make_analysis(self, include_proposals=True):
        questions = [
            main.AnalyzedQuestion(
                category=category,
                question=f"What is shown for {category}?",
            )
            for category in self.categories
        ]
        answers = [
            main.AnalyzedAnswer(
                category=category,
                question=f"What is shown for {category}?",
                answer=f"AI answer for {category}.",
            )
            for category in self.categories
        ]
        proposals = (
            [
                main.AnalyzedAnswer(
                    category=category,
                    question=f"What is shown for {category}?",
                    answer=f"Proposed reference for {category}.",
                )
                for category in self.categories
            ]
            if include_proposals
            else []
        )
        return main.AutoAnalyzeResult(
            image_description="A test image.",
            questions=questions,
            answers=answers,
            proposed_reference_answers=proposals,
        )

    def make_model_response(self, value):
        return SimpleNamespace(text=json.dumps(value))

    def test_saved_dataset_image_is_served_and_missing_images_return_not_found(self):
        save_response = self.client.post(
            "/dataset",
            data={"analysis": self.make_analysis().model_dump_json()},
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(save_response.status_code, 201)
        image_id = save_response.json()["image_id"]

        image_response = self.client.get(f"/dataset/{image_id}/image")
        self.assertEqual(image_response.status_code, 200)
        self.assertEqual(image_response.headers["content-type"], "image/png")
        self.assertEqual(image_response.content, self.image_bytes)

        missing_record_response = self.client.get(f"/dataset/{uuid4()}/image")
        self.assertEqual(missing_record_response.status_code, 404)

        saved_record = main.read_dataset_records()[0]
        (self.uploads_directory / Path(saved_record.stored_image_path).name).unlink()
        missing_file_response = self.client.get(f"/dataset/{image_id}/image")
        self.assertEqual(missing_file_response.status_code, 404)

    def test_ollama_response_is_validated_and_missing_lora_is_actionable(self):
        question_list = [
            main.DatasetQuestion(
                category=category,
                question=f"What is shown for {category}?",
                ai_answer="Gemini answer.",
            )
            for category in self.categories
        ]
        answer_payload = {
            "answers": [
                {"category": category, "answer": f"Qwen answer for {category}."}
                for category in self.categories
            ]
        }

        ollama_response = BytesIO(
            json.dumps(
                {"message": {"content": json.dumps(answer_payload)}}
            ).encode("utf-8")
        )
        with patch.object(main, "urlopen", return_value=ollama_response):
            answers = main.generate_ollama_answers(
                main.BASE_QWEN_MODEL,
                self.image_bytes,
                question_list,
            )
        self.assertEqual(set(answers), set(self.categories))

        missing_model_error = main.HTTPError(
            "http://127.0.0.1:11434/api/chat",
            404,
            "Not Found",
            None,
            None,
        )
        with patch.object(main, "urlopen", side_effect=missing_model_error):
            with self.assertRaises(main.ModelInferenceError) as error:
                main.generate_ollama_answers(
                    main.LORA_QWEN_MODEL,
                    self.image_bytes,
                    question_list,
                )
        self.assertIn("VISIONLOOP_LORA_OLLAMA_MODEL", str(error.exception))

    def test_model_status_reports_installed_base_and_missing_lora(self):
        response_body = BytesIO(
            json.dumps(
                {"models": [{"name": "qwen2.5vl:7b", "model": "qwen2.5vl:7b"}]}
            ).encode("utf-8")
        )
        model_config = {
            "base_qwen": ("Base Qwen", "qwen2.5vl:7b"),
            "lora_qwen": ("VisionLoop LoRA", "visionloop-qwen-lora"),
        }

        unavailable_provider = main.RemoteHTTPInferenceProvider(
            endpoint="",
            health_url="",
            provider_model="visionloop-qwen-lora",
            api_key="",
            timeout_seconds=2,
        )
        with patch.object(main, "PROVISIONAL_MODEL_CONFIG", model_config), patch.object(
            main, "LORA_INFERENCE_PROVIDER", unavailable_provider
        ), patch.object(main, "urlopen", return_value=response_body) as ollama_request:
            response = self.client.get("/models/status")

        self.assertEqual(response.status_code, 200)
        statuses = response.json()["models"]
        self.assertEqual([item["model_id"] for item in statuses], ["base_qwen", "lora_qwen"])
        self.assertTrue(statuses[0]["available"])
        self.assertEqual(statuses[0]["provider"], "ollama")
        self.assertIsNone(statuses[0]["error"])
        self.assertFalse(statuses[1]["available"])
        self.assertEqual(statuses[1]["ollama_model"], "visionloop-qwen-lora")
        self.assertEqual(statuses[1]["provider"], "remote_http")
        self.assertEqual(statuses[1]["provider_model"], "visionloop-qwen-lora")
        self.assertIn("not configured", statuses[1]["error"])
        self.assertEqual(ollama_request.call_args.args[0].get_method(), "GET")
        self.assertEqual(self.evaluations_path.read_bytes(), self.evaluations_before)

    def test_auto_analyze_generates_proposals_in_a_separate_image_call(self):
        question_map = {
            category: f"What is shown for {category}?"
            for category, _ in main.IMAGE_QUESTION_CATEGORIES
        }
        question_response = self.make_model_response(
            {
                "image_description": "A test image.",
                "questions": question_map,
            }
        )
        answer_responses = [
            SimpleNamespace(text=f"Generated answer {index}.")
            for index in range(len(self.categories))
        ]
        proposed_response = self.make_model_response(
            {
                "proposed_reference_answers": [
                    {
                        "category": category,
                        "question": question_map[slug],
                        "answer": f"Independent proposal {index}.",
                    }
                    for index, (slug, category) in enumerate(main.IMAGE_QUESTION_CATEGORIES)
                ]
            }
        )

        with patch.object(
            main.client.models,
            "generate_content",
            side_effect=[question_response, *answer_responses, proposed_response],
        ) as generate_content:
            response = self.client.post(
                "/auto-analyze",
                files={"image": ("test.png", self.image_bytes, "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(len(result["questions"]), 5)
        self.assertEqual(len(result["answers"]), 5)
        self.assertEqual(len(result["proposed_reference_answers"]), 5)
        self.assertEqual(generate_content.call_count, 7)
        calls = generate_content.call_args_list
        image_part = calls[0].kwargs["contents"][1]
        self.assertIs(calls[-1].kwargs["contents"][1], image_part)
        self.assertNotIn("Generated answer", calls[-1].kwargs["contents"][0])
        self.assertEqual(
            [item["category"] for item in result["proposed_reference_answers"]],
            self.categories,
        )

        save_response = self.client.post(
            "/dataset",
            data={"analysis": json.dumps(result)},
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(save_response.status_code, 201)
        saved_questions = save_response.json()["questions"]
        self.assertEqual(len(saved_questions), 5)
        self.assertEqual(
            [question["ai_answer"] for question in saved_questions],
            [answer["answer"] for answer in result["answers"]],
        )
        self.assertEqual(
            [
                question["proposed_reference_answer"]
                for question in saved_questions
            ],
            [
                answer["answer"]
                for answer in result["proposed_reference_answers"]
            ],
        )
        self.assertTrue(
            all(
                question["reference_answer"] == ""
                and question["verification_status"] == "pending"
                for question in saved_questions
            )
        )

    def test_auto_analyze_proposal_failure_returns_error_without_saving_dataset(self):
        question_map = {
            category: f"What is shown for {category}?"
            for category, _ in main.IMAGE_QUESTION_CATEGORIES
        }
        responses = [
            self.make_model_response(
                {"image_description": "A test image.", "questions": question_map}
            ),
            *[
                SimpleNamespace(text=f"Generated answer {index}.")
                for index in range(len(self.categories))
            ],
            genai_errors.APIError(
                429,
                {
                    "error": {
                        "message": "Quota exceeded: api_key=TEST_SECRET_SENTINEL",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            ),
        ]

        with patch.object(
            main.client.models,
            "generate_content",
            side_effect=responses,
        ):
            with self.assertLogs(main.logger, level="ERROR") as captured:
                response = self.client.post(
                    "/auto-analyze",
                    files={"image": ("test.png", self.image_bytes, "image/png")},
                )

        self.assertEqual(response.status_code, 502)
        self.assertIn("proposed-reference generation", response.json()["detail"])
        self.assertIn("APIError, HTTP 429", response.json()["detail"])
        self.assertIn("Quota exceeded", response.json()["detail"])
        self.assertNotIn("TEST_SECRET_SENTINEL", response.json()["detail"])
        log_output = "\n".join(captured.output)
        self.assertIn("stage=proposed_reference_generation", log_output)
        self.assertIn("exception_type=APIError", log_output)
        self.assertIn("upstream_http_status=429", log_output)
        self.assertIn("Quota exceeded", log_output)
        self.assertNotIn("TEST_SECRET_SENTINEL", log_output)
        self.assertEqual(main.read_dataset_records(), [])
        self.assertEqual(self.evaluations_path.read_bytes(), self.evaluations_before)

    def test_complete_auto_workflow_saves_and_evaluates_provisionally_once(self):
        question_map = {
            category: f"What is shown for {category}?"
            for category, _ in main.IMAGE_QUESTION_CATEGORIES
        }
        model_responses = [
            self.make_model_response(
                {"image_description": "A test image.", "questions": question_map}
            ),
            *[
                SimpleNamespace(text=f"AI answer {index}.")
                for index in range(len(self.categories))
            ],
            self.make_model_response(
                {
                    "proposed_reference_answers": [
                        {
                            "category": category,
                            "question": question_map[slug],
                            "answer": f"Proposed reference {index}.",
                        }
                        for index, (slug, category) in enumerate(
                            main.IMAGE_QUESTION_CATEGORIES
                        )
                    ]
                }
            ),
        ]
        with patch.object(
            main.client.models,
            "generate_content",
            side_effect=model_responses,
        ):
            analysis_response = self.client.post(
                "/auto-analyze",
                files={"image": ("test.png", self.image_bytes, "image/png")},
            )
        self.assertEqual(analysis_response.status_code, 200)
        analysis = analysis_response.json()

        idempotency_key = str(uuid4())
        save_response = self.client.post(
            "/dataset",
            data={
                "analysis": json.dumps(analysis),
                "idempotency_key": idempotency_key,
            },
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(save_response.status_code, 201)
        saved = save_response.json()

        retry_save = self.client.post(
            "/dataset",
            data={
                "analysis": json.dumps(analysis),
                "idempotency_key": idempotency_key,
            },
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(retry_save.status_code, 200)
        self.assertEqual(retry_save.json()["image_id"], saved["image_id"])
        self.assertEqual(len(main.read_dataset_records()), 1)

        duplicate_image_retry = self.client.post(
            "/dataset",
            data={
                "analysis": json.dumps(analysis),
                "idempotency_key": str(uuid4()),
            },
            files={"image": ("renamed-test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(duplicate_image_retry.status_code, 200)
        self.assertEqual(duplicate_image_retry.json()["image_id"], saved["image_id"])

        different_image = BytesIO()
        Image.new("RGB", (4, 4), color="red").save(different_image, format="PNG")
        conflicting_retry = self.client.post(
            "/dataset",
            data={
                "analysis": json.dumps(analysis),
                "idempotency_key": idempotency_key,
            },
            files={"image": ("different.png", different_image.getvalue(), "image/png")},
        )
        self.assertEqual(conflicting_retry.status_code, 409)
        self.assertEqual(len(main.read_dataset_records()), 1)

        reference_answers = {
            answer["category"]: answer["answer"]
            for answer in analysis["proposed_reference_answers"]
        }
        with patch.object(
            main,
            "generate_ollama_answers",
            return_value=reference_answers,
        ) as base_inference, patch.object(
            main.LORA_INFERENCE_PROVIDER,
            "generate_answers",
            return_value=reference_answers,
        ) as lora_inference:
            evaluation_response = self.client.post(
                f"/evaluate-provisional/{saved['image_id']}",
                json={"models": ["base_qwen", "lora_qwen"]},
            )
            retry_evaluation = self.client.post(
                f"/evaluate-provisional/{saved['image_id']}",
                json={"models": ["base_qwen", "lora_qwen"]},
            )
        base_inference.assert_called_once()
        lora_inference.assert_called_once()
        self.assertEqual(
            base_inference.call_args.kwargs["model_name"],
            main.PROVISIONAL_MODEL_CONFIG["base_qwen"][1],
        )
        self.assertEqual(
            base_inference.call_args.kwargs["image_bytes"],
            lora_inference.call_args.kwargs["image_bytes"],
        )
        self.assertEqual(
            base_inference.call_args.kwargs["questions"],
            lora_inference.call_args.kwargs["questions"],
        )

        self.assertEqual(evaluation_response.status_code, 200)
        self.assertEqual(evaluation_response.json()["status"], "completed")
        model_results = evaluation_response.json()["models"]
        self.assertEqual([item["status"] for item in model_results], ["completed", "completed"])
        for item in model_results:
            evaluation = item["evaluation"]
            self.assertTrue(evaluation["is_provisional"])
            self.assertEqual(evaluation["reference_source"], "ai_proposed")
            self.assertEqual(evaluation["overall_accuracy"], 100)
        self.assertEqual(retry_evaluation.status_code, 200)
        base_inference.assert_called_once()
        lora_inference.assert_called_once()
        self.assertEqual(len(main.read_evaluation_results()), 2)
        saved_after_evaluation = main.read_dataset_records()[0]
        self.assertTrue(
            all(
                question.reference_answer == ""
                and question.verification_status == "pending"
                for question in saved_after_evaluation.questions
            )
        )

    def test_partial_model_failure_preserves_success_and_retries_only_failed_model(self):
        save_response = self.client.post(
            "/dataset",
            data={"analysis": self.make_analysis().model_dump_json()},
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(save_response.status_code, 201)
        image_id = save_response.json()["image_id"]
        reference_answers = {
            question.category: question.proposed_reference_answer
            for question in main.read_dataset_records()[0].questions
        }

        with patch.object(
            main,
            "generate_ollama_answers",
            return_value=reference_answers,
        ) as base_inference, patch.object(
            main.LORA_INFERENCE_PROVIDER,
            "generate_answers",
            side_effect=main.ModelInferenceError("LoRA model unavailable."),
        ) as lora_inference:
            first_response = self.client.post(
                f"/evaluate-provisional/{image_id}",
                json={"models": ["base_qwen", "lora_qwen"]},
            )
        base_inference.assert_called_once()
        lora_inference.assert_called_once()
        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(first_response.json()["status"], "partial")
        self.assertEqual(
            [item["status"] for item in first_response.json()["models"]],
            ["completed", "failed"],
        )
        base_evaluation_id = first_response.json()["models"][0]["evaluation"]["evaluation_id"]
        self.assertEqual(len(main.read_evaluation_results()), 1)

        with patch.object(
            main.LORA_INFERENCE_PROVIDER,
            "generate_answers",
            return_value=reference_answers,
        ) as retry_inference:
            retry_response = self.client.post(
                f"/evaluate-provisional/{image_id}",
                json={"models": ["lora_qwen"]},
            )
        self.assertEqual(retry_response.status_code, 200)
        self.assertEqual(retry_response.json()["status"], "completed")
        self.assertEqual(retry_inference.call_count, 1)
        self.assertEqual(len(main.read_evaluation_results()), 2)
        self.assertEqual(
            main.read_evaluation_results()[0].evaluation_id,
            main.UUID(base_evaluation_id),
        )

    def test_base_and_lora_keep_independent_answers_and_scores_for_same_inputs(self):
        save_response = self.client.post(
            "/dataset",
            data={"analysis": self.make_analysis().model_dump_json()},
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(save_response.status_code, 201)
        image_id = save_response.json()["image_id"]
        record = main.read_dataset_records()[0]
        base_answers = {
            question.category: question.proposed_reference_answer
            for question in record.questions
        }
        lora_answers = {
            question.category: f"Distinct LoRA answer for {question.category}."
            for question in record.questions
        }
        dataset_before_evaluation = self.dataset_path.read_bytes()

        with patch.object(
            main,
            "generate_ollama_answers",
            return_value=base_answers,
        ) as base_inference, patch.object(
            main.LORA_INFERENCE_PROVIDER,
            "generate_answers",
            return_value=lora_answers,
        ) as lora_inference, patch.object(
            main,
            "evaluate_semantic_match",
            return_value=main.SemanticJudgeResponse(score=10, explanation="Not equivalent."),
        ) as semantic_judge:
            response = self.client.post(
                f"/evaluate-provisional/{image_id}",
                json={"models": ["base_qwen", "lora_qwen"]},
            )

        self.assertEqual(response.status_code, 200)
        results = {item["model_id"]: item for item in response.json()["models"]}
        base = results["base_qwen"]["evaluation"]
        lora = results["lora_qwen"]["evaluation"]
        self.assertEqual(base["overall_accuracy"], 100)
        self.assertEqual(lora["overall_accuracy"], 0)
        self.assertNotEqual(
            base["question_results"][0]["ai_answer"],
            lora["question_results"][0]["ai_answer"],
        )
        self.assertEqual(semantic_judge.call_count, 5)

        base_inference.assert_called_once()
        lora_inference.assert_called_once()
        self.assertEqual(
            base_inference.call_args.kwargs["image_bytes"],
            lora_inference.call_args.kwargs["image_bytes"],
        )
        self.assertEqual(
            base_inference.call_args.kwargs["questions"],
            lora_inference.call_args.kwargs["questions"],
        )
        saved_record = main.read_dataset_records()[0]
        self.assertEqual(self.dataset_path.read_bytes(), dataset_before_evaluation)
        self.assertTrue(
            all(
                question.reference_answer == ""
                and question.verification_status == "pending"
                for question in saved_record.questions
            )
        )

    def test_save_keeps_proposals_unverified_until_explicit_approval(self):
        response = self.client.post(
            "/dataset",
            data={"analysis": self.make_analysis().model_dump_json()},
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )

        self.assertEqual(response.status_code, 201)
        saved = response.json()
        self.assertEqual(len(saved["questions"]), 5)
        for question in saved["questions"]:
            self.assertTrue(question["ai_answer"].startswith("AI answer"))
            self.assertTrue(
                question["proposed_reference_answer"].startswith("Proposed reference")
            )
            self.assertEqual(question["reference_answer"], "")
            self.assertEqual(question["verification_status"], "pending")

        evaluation_response = self.client.post(f"/evaluate/{saved['image_id']}")
        self.assertEqual(evaluation_response.status_code, 409)

        selected_category = self.categories[0]
        approve_response = self.client.post(
            f"/dataset/{saved['image_id']}/approve-proposed-references",
            json={"categories": [selected_category]},
        )

        self.assertEqual(approve_response.status_code, 200)
        updated_questions = {
            question["category"]: question
            for question in approve_response.json()["questions"]
        }
        approved = updated_questions[selected_category]
        self.assertEqual(approved["reference_answer"], approved["proposed_reference_answer"])
        self.assertEqual(approved["verification_status"], "verified")
        for category in self.categories[1:]:
            self.assertEqual(updated_questions[category]["reference_answer"], "")
            self.assertEqual(updated_questions[category]["verification_status"], "pending")
        self.assertEqual(
            self.client.post(f"/evaluate/{saved['image_id']}").status_code,
            409,
        )
        self.assertEqual(self.evaluations_path.read_bytes(), self.evaluations_before)

    def test_legacy_records_without_proposals_remain_readable_and_unchanged(self):
        record = main.DatasetRecord(
            image_id="8dd3f2a4-4c80-4f69-9f31-ec0c4471a7ec",
            image_filename="legacy.png",
            stored_image_path="uploads/legacy.png",
            image_description="Legacy record.",
            questions=[
                main.DatasetQuestion(
                    category=category,
                    question=f"Question for {category}?",
                    ai_answer=f"AI answer for {category}.",
                    reference_answer=f"Approved answer for {category}.",
                    verification_status="verified",
                )
                for category in self.categories
            ],
            created_at=main.datetime.now(main.timezone.utc),
        )
        legacy_data = record.model_dump(mode="json")
        for question in legacy_data["questions"]:
            question.pop("proposed_reference_answer")
        self.dataset_path.write_text(json.dumps([legacy_data]), encoding="utf-8")
        original_data = self.dataset_path.read_bytes()

        response = self.client.get("/dataset")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            all(
                question["proposed_reference_answer"] == ""
                and question["verification_status"] == "verified"
                for question in response.json()[0]["questions"]
            )
        )
        self.assertEqual(
            response.json()[0]["questions"][0]["reference_answer"],
            "Approved answer for Object identification.",
        )
        self.assertEqual(self.dataset_path.read_bytes(), original_data)

    def test_approval_without_a_proposed_answer_does_not_change_the_record(self):
        analysis = self.make_analysis(include_proposals=False)
        response = self.client.post(
            "/dataset",
            data={"analysis": analysis.model_dump_json()},
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(response.status_code, 201)
        image_id = response.json()["image_id"]
        dataset_before = self.dataset_path.read_bytes()

        approval = self.client.post(
            f"/dataset/{image_id}/approve-proposed-references",
            json={"categories": [self.categories[0]]},
        )

        self.assertEqual(approval.status_code, 409)
        self.assertEqual(self.dataset_path.read_bytes(), dataset_before)
        self.assertEqual(self.evaluations_path.read_bytes(), self.evaluations_before)

    def test_remote_lora_health_status_is_reported_without_exposing_credentials(self):
        provider = main.RemoteHTTPInferenceProvider(
            endpoint="http://127.0.0.1:8123/infer",
            health_url="http://127.0.0.1:8123/health",
            provider_model="visionloop-lora-v1",
            api_key="unit-test-secret",
            timeout_seconds=2,
        )
        ollama_response = BytesIO(
            json.dumps({"models": [{"name": "qwen2.5vl:7b"}]}).encode("utf-8")
        )
        health_response = BytesIO(b'{"status":"ok"}')

        with patch.object(main, "LORA_INFERENCE_PROVIDER", provider), patch.object(
            main, "urlopen", side_effect=[ollama_response, health_response]
        ) as requests:
            response = self.client.get("/models/status")

        self.assertEqual(response.status_code, 200)
        statuses = {item["model_id"]: item for item in response.json()["models"]}
        self.assertTrue(statuses["base_qwen"]["available"])
        self.assertTrue(statuses["lora_qwen"]["available"])
        self.assertEqual(statuses["lora_qwen"]["provider"], "remote_http")
        self.assertEqual(
            statuses["lora_qwen"]["provider_model"],
            "visionloop-lora-v1",
        )
        self.assertNotIn("unit-test-secret", response.text)
        self.assertEqual(requests.call_count, 2)
        health_request = requests.call_args_list[1].args[0]
        self.assertEqual(health_request.full_url, provider.health_url)
        self.assertEqual(
            health_request.headers.get("Authorization"),
            "Bearer unit-test-secret",
        )

    def test_remote_lora_provider_validates_inference_payload_and_answers(self):
        provider = main.RemoteHTTPInferenceProvider(
            endpoint="https://inference.example.test/generate",
            health_url="https://inference.example.test/health",
            provider_model="visionloop-lora-v1",
            api_key="unit-test-secret",
            timeout_seconds=2,
        )
        questions = [
            main.DatasetQuestion(
                category=category,
                question=f"What is shown for {category}?",
                ai_answer="Gemini answer.",
            )
            for category in self.categories
        ]
        answer_payload = {
            "answers": [
                {"category": category, "answer": f"Remote answer for {category}."}
                for category in self.categories
            ]
        }
        response_body = BytesIO(json.dumps(answer_payload).encode("utf-8"))

        with patch.object(main, "urlopen", return_value=response_body) as request_call:
            answers = provider.generate_answers(self.image_bytes, questions)

        request = request_call.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "visionloop-lora-v1")
        self.assertEqual(
            payload["image_base64"],
            main.base64.b64encode(self.image_bytes).decode("ascii"),
        )
        self.assertEqual(
            [question["category"] for question in payload["questions"]],
            self.categories,
        )
        self.assertEqual(
            request.headers.get("Authorization"),
            "Bearer unit-test-secret",
        )
        self.assertEqual(set(answers), set(self.categories))

    def test_remote_lora_inference_failure_does_not_save_history_or_leak_config(self):
        save_response = self.client.post(
            "/dataset",
            data={"analysis": self.make_analysis().model_dump_json()},
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(save_response.status_code, 201)
        image_id = save_response.json()["image_id"]
        provider = main.RemoteHTTPInferenceProvider(
            endpoint="https://inference.example.test/generate",
            health_url="https://inference.example.test/health",
            provider_model="visionloop-lora-v1",
            api_key="unit-test-secret",
            timeout_seconds=2,
        )
        history_before = self.evaluations_path.read_bytes()
        inference_error = main.HTTPError(
            provider.endpoint,
            503,
            "Service Unavailable",
            None,
            None,
        )

        with patch.object(main, "LORA_INFERENCE_PROVIDER", provider), patch.object(
            main, "urlopen", side_effect=inference_error
        ), self.assertLogs("backend.main", level="WARNING") as captured_logs:
            response = self.client.post(
                f"/evaluate-provisional/{image_id}",
                json={"models": ["lora_qwen"]},
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()["models"][0]
        self.assertEqual(result["status"], "failed")
        self.assertIn("HTTP 503", result["error"])
        self.assertNotIn("unit-test-secret", response.text)
        self.assertNotIn(provider.endpoint, response.text)
        self.assertNotIn("unit-test-secret", "\n".join(captured_logs.output))
        self.assertNotIn(provider.endpoint, "\n".join(captured_logs.output))
        self.assertEqual(self.evaluations_path.read_bytes(), history_before)

    def test_base_qwen_inference_never_calls_remote_lora_provider(self):
        save_response = self.client.post(
            "/dataset",
            data={"analysis": self.make_analysis().model_dump_json()},
            files={"image": ("test.png", self.image_bytes, "image/png")},
        )
        self.assertEqual(save_response.status_code, 201)
        image_id = save_response.json()["image_id"]
        answers = {
            question.category: question.proposed_reference_answer
            for question in main.read_dataset_records()[0].questions
        }

        with patch.object(
            main,
            "generate_ollama_answers",
            return_value=answers,
        ) as base_inference, patch.object(
            main.LORA_INFERENCE_PROVIDER,
            "generate_answers",
            side_effect=AssertionError("Base Qwen must not call the remote LoRA provider."),
        ) as lora_inference:
            response = self.client.post(
                f"/evaluate-provisional/{image_id}",
                json={"models": ["base_qwen"]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "completed")
        base_inference.assert_called_once()
        lora_inference.assert_not_called()
        self.assertEqual(len(main.read_evaluation_results()), 1)


if __name__ == "__main__":
    unittest.main()
