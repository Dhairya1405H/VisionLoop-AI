import json
import os
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "test-only")

from fastapi.testclient import TestClient

from backend import main


class MockOllamaResponse:
    def __init__(self, content: str):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return json.dumps({"message": {"content": self.content}}).encode("utf-8")


class SemanticBenchmarkEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.report_path = Path(self.temporary_directory.name) / "comparison.json"
        self.path_patcher = patch.object(
            main,
            "BENCHMARK_COMPARISON_REPORT_PATH",
            self.report_path,
        )
        self.path_patcher.start()
        self.addCleanup(self.path_patcher.stop)
        self.report = [
            {
                "question": "What is 2 + 2?",
                "reference": "4",
                "base_prediction": "4",
                "lora_prediction": "5",
            },
            {
                "question": "What color and shape is shown?",
                "reference": "A blue square",
                "base_prediction": "A square that is blue",
                "lora_prediction": "A blue circle",
            },
            {
                "question": "What color is the object?",
                "reference": "Green",
                "base_prediction": "Red",
                "lora_prediction": "Yellow",
            },
            {
                "question": "Is the object safe?",
                "reference": "It is safe and not safe",
                "base_prediction": "It is safe",
                "lora_prediction": "It is dangerous",
            },
        ]
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")
        self.client = TestClient(main.app)

    @staticmethod
    def _judgement(
        index: int,
        reference_status: str,
        base_score: int,
        lora_score: int,
    ):
        return {
            "question_index": index,
            "reference_status": reference_status,
            "reference_explanation": (
                "The reference is contradictory."
                if reference_status == "questionable"
                else "The reference is clear enough for comparison."
            ),
            "base_qwen": {
                "semantic_score": base_score,
                "explanation": "Base Qwen semantic explanation.",
            },
            "lora_qwen": {
                "semantic_score": lora_score,
                "explanation": "LoRA semantic explanation.",
            },
        }

    def _mock_judge(self, content: str):
        return patch.object(
            main,
            "urlopen",
            return_value=MockOllamaResponse(content),
        )

    def test_classifies_both_models_and_excludes_questionable_references(self):
        payload = {
            "judgements": [
                self._judgement(0, "usable", 80, 79),
                self._judgement(1, "usable", 50, 80),
                self._judgement(2, "usable", 49, 0),
                self._judgement(3, "questionable", 95, 10),
            ]
        }
        exact_match_before = self.client.get("/benchmark/comparison").json()
        report_before = self.report_path.read_bytes()

        with self._mock_judge(json.dumps(payload)) as ollama_request:
            response = self.client.post("/benchmark/comparison/semantic-evaluation")

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["evaluation_type"], "local_llm_as_judge")
        self.assertEqual(result["evaluator_model"], main.BASE_QWEN_MODEL)
        self.assertFalse(result["ground_truth_verified"])
        self.assertEqual(result["questionable_reference_count"], 1)
        self.assertEqual(result["usable_reference_count"], 3)
        self.assertEqual(
            result["base_qwen"],
            {
                "scored_question_count": 3,
                "excluded_question_count": 1,
                "correct_count": 1,
                "partial_count": 1,
                "incorrect_count": 1,
            },
        )
        self.assertEqual(
            result["lora_qwen"],
            {
                "scored_question_count": 3,
                "excluded_question_count": 1,
                "correct_count": 1,
                "partial_count": 1,
                "incorrect_count": 1,
            },
        )
        self.assertEqual(
            [item["base_semantic"]["classification"] for item in result["questions"]],
            ["CORRECT", "PARTIAL", "INCORRECT", "CORRECT"],
        )
        self.assertEqual(
            [item["lora_semantic"]["classification"] for item in result["questions"]],
            ["PARTIAL", "CORRECT", "INCORRECT", "INCORRECT"],
        )
        self.assertFalse(result["questions"][3]["included_in_aggregate"])
        self.assertEqual(
            result["questions"][3]["reference_status"],
            "questionable",
        )
        request = ollama_request.call_args.args[0]
        self.assertEqual(request.full_url, f"{main.OLLAMA_BASE_URL}/api/chat")
        self.assertEqual(
            json.loads(request.data)["model"],
            main.BASE_QWEN_MODEL,
        )
        self.assertEqual(self.client.get("/benchmark/comparison").json(), exact_match_before)
        self.assertEqual(self.report_path.read_bytes(), report_before)

    def test_rejects_invalid_ollama_judge_response(self):
        with self._mock_judge('{"judgements":[]}'):
            response = self.client.post("/benchmark/comparison/semantic-evaluation")

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"],
            "Local Ollama semantic evaluator returned invalid results.",
        )

    def test_returns_clear_error_when_ollama_is_unavailable(self):
        with patch.object(main, "urlopen", side_effect=URLError("Connection refused")):
            response = self.client.post("/benchmark/comparison/semantic-evaluation")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "Local Ollama semantic evaluator is unavailable.",
        )

    def test_surfaces_ollama_api_errors(self):
        upstream_error = HTTPError(
            f"{main.OLLAMA_BASE_URL}/api/chat",
            500,
            "Internal Server Error",
            hdrs=None,
            fp=None,
        )
        with patch.object(main, "urlopen", side_effect=upstream_error):
            response = self.client.post("/benchmark/comparison/semantic-evaluation")

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"],
            "Local Ollama semantic evaluator returned HTTP 500.",
        )

    def test_reports_when_local_evaluator_model_is_not_installed(self):
        missing_model = HTTPError(
            f"{main.OLLAMA_BASE_URL}/api/chat",
            404,
            "Not Found",
            hdrs=None,
            fp=None,
        )
        with patch.object(main, "urlopen", side_effect=missing_model):
            response = self.client.post("/benchmark/comparison/semantic-evaluation")

        self.assertEqual(response.status_code, 503)
        self.assertIn("is not installed", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
