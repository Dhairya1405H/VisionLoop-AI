import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

os.environ["GEMINI_API_KEY"] = "test-only"

from fastapi.testclient import TestClient

from backend import main


class ModelAnswerEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        storage_directory = Path(self.temporary_directory.name)
        self.dataset_path = storage_directory / "ground_truth_dataset.json"
        self.evaluations_path = storage_directory / "evaluation_results.json"
        self.dataset_path_patcher = patch.object(main, "DATASET_STORAGE_PATH", self.dataset_path)
        self.evaluations_path_patcher = patch.object(
            main, "EVALUATION_STORAGE_PATH", self.evaluations_path
        )
        self.dataset_path_patcher.start()
        self.evaluations_path_patcher.start()
        self.addCleanup(self.dataset_path_patcher.stop)
        self.addCleanup(self.evaluations_path_patcher.stop)

        self.image_id = uuid4()
        self.record = main.DatasetRecord(
            image_id=self.image_id,
            image_filename="test.webp",
            stored_image_path="uploads/test.webp",
            image_description="A test image.",
            questions=[
                main.DatasetQuestion(
                    category="Object identification",
                    question="Which animal is shown?",
                    ai_answer="ignored stored answer",
                    reference_answer="Cat.",
                    verification_status="verified",
                ),
                main.DatasetQuestion(
                    category="Scene understanding",
                    question="What setting is shown?",
                    ai_answer="ignored stored answer",
                    reference_answer="A garden.",
                    verification_status="verified",
                ),
            ],
            created_at=main.datetime.now(main.timezone.utc),
        )
        main.write_dataset_records([self.record])
        self.dataset_before = self.dataset_path.read_bytes()
        self.client = TestClient(main.app)

    def test_evaluates_categories_and_appends_model_attributed_history(self):
        existing_result = main.EvaluationResult(
            evaluation_id=uuid4(),
            image_id=self.image_id,
            evaluated_at=main.datetime.now(main.timezone.utc),
            overall_accuracy=100,
            correct_count=1,
            incorrect_count=0,
            category_accuracy=[
                main.CategoryAccuracy(
                    category="Object identification",
                    accuracy_percentage=100,
                    correct_count=1,
                    incorrect_count=0,
                    total_count=1,
                )
            ],
            question_results=[
                main.QuestionEvaluation(
                    category="Object identification",
                    question="Which animal is shown?",
                    ai_answer="Cat.",
                    reference_answer="Cat.",
                    evaluation_method="normalized_exact_match",
                    score=100,
                    correctness_label="correct",
                    explanation="Existing evaluation.",
                )
            ],
        )
        main.write_evaluation_results([existing_result])
        gemini_response = type(
            "GeminiResponse",
            (),
            {"text": json.dumps({"score": 79, "explanation": "Partially correct."})},
        )()

        with patch.object(
            main.client.models, "generate_content", return_value=gemini_response
        ) as generate_content:
            response = self.client.post(
                f"/evaluate-model-answers/{self.image_id}",
                json={
                    "answers": [
                        {"category": "Object identification", "answer": "CAT"},
                        {"category": "Scene understanding", "answer": "A park."},
                    ]
                },
            )

        self.assertEqual(response.status_code, 201)
        result = response.json()
        self.assertEqual(
            result["evaluated_model_name"],
            "Qwen2.5-VL-7B-Instruct + VisionLoop LoRA",
        )
        self.assertEqual(result["correct_count"], 1)
        self.assertEqual(result["incorrect_count"], 1)
        self.assertEqual(result["overall_accuracy"], 50)
        self.assertEqual(
            [question["evaluation_method"] for question in result["question_results"]],
            ["normalized_exact_match", "gemini_semantic"],
        )
        self.assertEqual(
            [question["correctness_label"] for question in result["question_results"]],
            ["correct", "incorrect"],
        )
        self.assertEqual(result["category_accuracy"][1]["accuracy_percentage"], 0)
        generate_content.assert_called_once()

        history = main.read_evaluation_results()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].evaluation_id, existing_result.evaluation_id)
        self.assertEqual(history[1].evaluated_model_name, result["evaluated_model_name"])
        self.assertEqual(self.dataset_path.read_bytes(), self.dataset_before)

    def test_rejects_missing_duplicate_and_unknown_categories(self):
        missing_response = self.client.post(
            f"/evaluate-model-answers/{self.image_id}",
            json={
                "answers": [
                    {"category": "Object identification", "answer": "Cat"}
                ]
            },
        )
        duplicate_response = self.client.post(
            f"/evaluate-model-answers/{self.image_id}",
            json={
                "answers": [
                    {"category": "Object identification", "answer": "Cat"},
                    {"category": "Object identification", "answer": "Dog"},
                ]
            },
        )
        unknown_dataset_category_response = self.client.post(
            f"/evaluate-model-answers/{self.image_id}",
            json={
                "answers": [
                    {"category": "Object identification", "answer": "Cat"},
                    {"category": "Colors and attributes", "answer": "Blue"},
                ]
            },
        )
        invalid_category_response = self.client.post(
            f"/evaluate-model-answers/{self.image_id}",
            json={
                "answers": [
                    {"category": "Object identification", "answer": "Cat"},
                    {"category": "Not a category", "answer": "Unknown"},
                ]
            },
        )

        self.assertEqual(missing_response.status_code, 422)
        self.assertIn("Missing categories", missing_response.json()["detail"])
        self.assertEqual(duplicate_response.status_code, 422)
        self.assertEqual(unknown_dataset_category_response.status_code, 422)
        self.assertIn("Unknown categories", unknown_dataset_category_response.json()["detail"])
        self.assertEqual(invalid_category_response.status_code, 422)
        self.assertEqual(main.read_evaluation_results(), [])

    def test_uses_supplied_model_name_exactly(self):
        model_name = "  Custom Vision Model  "
        response = self.client.post(
            f"/evaluate-model-answers/{self.image_id}",
            json={
                "model_name": model_name,
                "answers": [
                    {"category": "Object identification", "answer": "Cat."},
                    {"category": "Scene understanding", "answer": "A garden."},
                ],
            },
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["evaluated_model_name"], model_name)
        self.assertEqual(
            main.read_evaluation_results()[0].evaluated_model_name,
            model_name,
        )

    def test_requires_verified_non_empty_references(self):
        self.record.questions[0].verification_status = "pending"
        main.write_dataset_records([self.record])

        response = self.client.post(
            f"/evaluate-model-answers/{self.image_id}",
            json={
                "answers": [
                    {"category": "Object identification", "answer": "Cat"},
                    {"category": "Scene understanding", "answer": "Garden"},
                ]
            },
        )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(main.read_evaluation_results(), [])

    def test_existing_evaluation_endpoint_keeps_its_response_shape(self):
        gemini_response = type(
            "GeminiResponse",
            (),
            {"text": json.dumps({"score": 85, "explanation": "Mostly correct."})},
        )()
        overloaded_response = main.genai_errors.ServerError(
            503,
            {
                "error": {
                    "message": "This model is currently experiencing high demand. "
                    "Spikes in demand are usually temporary.",
                }
            },
        )

        with patch.object(
            main.client.models,
            "generate_content",
            side_effect=[overloaded_response, gemini_response, gemini_response],
        ) as generate_content, patch.object(main.time, "sleep") as sleep:
            response = self.client.post(f"/evaluate/{self.image_id}")

        self.assertEqual(response.status_code, 201)
        self.assertNotIn("evaluated_model_name", response.json())
        self.assertEqual(generate_content.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [0.5],
        )
        self.assertEqual(len(main.read_evaluation_results()), 1)
        history_response = self.client.get(f"/evaluations/{self.image_id}")
        self.assertEqual(history_response.status_code, 200)
        self.assertEqual(len(history_response.json()), 1)
        self.assertEqual(
            history_response.json()[0]["evaluation_id"],
            response.json()["evaluation_id"],
        )

    def test_semantic_provider_failure_is_logged_without_response_data_and_not_saved(self):
        private_detail = "provider failure containing a private-key-do-not-log marker"

        class ProviderFailure(Exception):
            code = 429

        with patch.object(
            main.client.models,
            "generate_content",
            side_effect=ProviderFailure(private_detail),
        ):
            with self.assertLogs(main.logger, level="ERROR") as captured:
                response = self.client.post(f"/evaluate/{self.image_id}")

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"],
            "Semantic answer evaluation failed. Please try again later.",
        )
        self.assertIn("ProviderFailure", captured.output[0])
        self.assertIn("upstream_http_status=429", captured.output[0])
        self.assertNotIn("private-key-do-not-log", captured.output[0])
        self.assertEqual(main.read_evaluation_results(), [])
        self.assertEqual(self.dataset_path.read_bytes(), self.dataset_before)
        history_response = self.client.get(f"/evaluations/{self.image_id}")
        self.assertEqual(history_response.status_code, 404)

    def test_persistent_gemini_overload_logs_safe_details_and_is_not_saved(self):
        overload = main.genai_errors.ServerError(
            503,
            {
                "error": {
                    "message": "Service is overloaded; api_key=private-key-do-not-log",
                }
            },
        )

        with patch.object(
            main.client.models, "generate_content", side_effect=overload
        ) as generate_content, patch.object(main.time, "sleep") as sleep:
            with self.assertLogs(main.logger, level="ERROR") as captured:
                response = self.client.post(f"/evaluate/{self.image_id}")

        logged_output = "\n".join(captured.output)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"],
            "Semantic answer evaluation failed. Please try again later.",
        )
        self.assertEqual(generate_content.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertIn("upstream_http_status=503", logged_output)
        self.assertIn("Service is overloaded", logged_output)
        self.assertIn("[REDACTED]", logged_output)
        self.assertNotIn("private-key-do-not-log", logged_output)
        self.assertEqual(main.read_evaluation_results(), [])
        self.assertEqual(self.dataset_path.read_bytes(), self.dataset_before)


if __name__ == "__main__":
    unittest.main()
