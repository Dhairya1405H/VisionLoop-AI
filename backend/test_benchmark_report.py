import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import main


class BenchmarkReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.report_path = Path(self.temporary_directory.name) / "visionloop_benchmark_report.json"
        self.comparison_report_path = (
            Path(self.temporary_directory.name) / "visionloop_base_lora_comparison.json"
        )
        self.report_path_patcher = patch.object(main, "BENCHMARK_REPORT_PATH", self.report_path)
        self.comparison_report_path_patcher = patch.object(
            main,
            "BENCHMARK_COMPARISON_REPORT_PATH",
            self.comparison_report_path,
        )
        self.report_path_patcher.start()
        self.comparison_report_path_patcher.start()
        self.addCleanup(self.report_path_patcher.stop)
        self.addCleanup(self.comparison_report_path_patcher.stop)
        self.client = TestClient(main.app)

    def test_returns_complete_benchmark_report(self):
        report = {"report": "complete report", "payload": {"nested": ["unchanged"]}}
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

        response = self.client.get("/benchmark/report")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), report)

    def test_returns_404_when_benchmark_report_is_missing(self):
        response = self.client.get("/benchmark/report")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Benchmark report not found.")

    def test_returns_comparison_predictions_and_normalized_exact_matches(self):
        report = [
            {
                "question": "Which animal is shown?",
                "reference": "Cat!",
                "base_prediction": "cat",
                "lora_prediction": "Dog",
                "verification_status": "verified",
            },
            {
                "question": "What color is the car?",
                "reference": "Blue car",
                "base_prediction": "A red car",
                "lora_prediction": "blue car.",
            },
        ]
        self.comparison_report_path.write_text(json.dumps(report), encoding="utf-8")

        response = self.client.get("/benchmark/comparison")

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["exact_match_method"], "normalized_exact_match")
        self.assertEqual(result["total_questions"], 2)
        self.assertEqual(result["base_exact_matches"], 1)
        self.assertEqual(result["lora_exact_matches"], 1)
        self.assertEqual(
            result["comparisons"],
            [
                {
                    "question": "Which animal is shown?",
                    "reference_answer": "Cat!",
                    "base_prediction": "cat",
                    "base_exact_match": True,
                    "lora_prediction": "Dog",
                    "lora_exact_match": False,
                },
                {
                    "question": "What color is the car?",
                    "reference_answer": "Blue car",
                    "base_prediction": "A red car",
                    "base_exact_match": False,
                    "lora_prediction": "blue car.",
                    "lora_exact_match": True,
                },
            ],
        )
        self.assertNotIn("verification_status", response.text)

    def test_returns_saved_comparison_report_without_verification_metadata(self):
        report_path = (
            Path(__file__).resolve().parents[1]
            / "benchmark_reports"
            / "visionloop_base_lora_comparison.json"
        )
        with patch.object(main, "BENCHMARK_COMPARISON_REPORT_PATH", report_path):
            response = self.client.get("/benchmark/comparison")

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["total_questions"], 5)
        self.assertEqual(len(result["comparisons"]), 5)
        self.assertNotIn("verification_status", response.text)

    def test_returns_404_when_comparison_report_is_missing(self):
        response = self.client.get("/benchmark/comparison")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Benchmark comparison report not found.")

    def test_returns_500_when_comparison_report_is_invalid(self):
        self.comparison_report_path.write_text(
            json.dumps([{"question": "Missing other fields"}]),
            encoding="utf-8",
        )

        response = self.client.get("/benchmark/comparison")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Benchmark comparison report is invalid.")


if __name__ == "__main__":
    unittest.main()
