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
        self.report_path_patcher = patch.object(main, "BENCHMARK_REPORT_PATH", self.report_path)
        self.report_path_patcher.start()
        self.addCleanup(self.report_path_patcher.stop)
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


if __name__ == "__main__":
    unittest.main()
