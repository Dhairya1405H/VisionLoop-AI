import base64
import json
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from remote_lora_service import app as service


class FakeRuntime:
    def __init__(self, ready=True):
        self.ready = ready
        self.adapter_loaded = ready
        self.received_image = None
        self.received_questions = None
        self.answers = None

    def load(self):
        return None

    def generate_answers(self, image, questions):
        self.received_image = image
        self.received_questions = questions
        if self.answers is not None:
            return self.answers
        return {
            (question.question_id if question.question_id is not None else question.category): (
                f"Answer for {question.question_id or question.category}."
            )
            for question in questions
        }


class FailingRuntime(FakeRuntime):
    def generate_answers(self, image, questions):
        super().generate_answers(image, questions)
        raise RuntimeError("private model or credential details")


class StartupFailRuntime(FakeRuntime):
    def __init__(self):
        super().__init__(ready=False)

    def load(self):
        raise RuntimeError("private startup details")


class RemoteLoRAServiceTests(unittest.TestCase):
    def setUp(self):
        self.runtime = FakeRuntime()
        self.client = TestClient(
            service.create_app(
                runtime=self.runtime,
                api_key="test-service-key",
                model_name=service.DEFAULT_MODEL_NAME,
            )
        )
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.image_bytes = self.make_png()
        self.payload = {
            "model": service.DEFAULT_MODEL_NAME,
            "image_base64": base64.b64encode(self.image_bytes).decode("ascii"),
            "questions": [
                {"category": category, "question": f"What is shown for {category}?"}
                for category in service.QUESTION_CATEGORIES
            ],
        }

    @staticmethod
    def make_png():
        buffer = BytesIO()
        Image.new("RGB", (4, 4), color="blue").save(buffer, format="PNG")
        return buffer.getvalue()

    def test_health_is_ready_only_after_runtime_and_key_are_ready(self):
        self.runtime.ready = False
        self.runtime.adapter_loaded = False
        app = service.create_app(
            runtime=self.runtime,
            api_key="test-service-key",
        )

        with TestClient(app) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"status": "not_ready", "ready": False})

        self.runtime.ready = True
        self.runtime.adapter_loaded = True
        app = service.create_app(runtime=self.runtime, api_key="test-service-key")
        with TestClient(app) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ready"])
        self.assertTrue(response.json()["adapter_loaded"])
        self.assertEqual(response.json()["base_model"], service.BASE_MODEL_ID)
        self.assertEqual(response.json()["revision"], service.BASE_MODEL_REVISION)
        self.assertNotIn("test-service-key", response.text)

    def test_inference_matches_backend_contract_and_returns_ordered_answers(self):
        response = self.client.post(
            "/infer",
            json=self.payload,
            headers={"Authorization": "Bearer test-service-key"},
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(
            [answer["category"] for answer in result["answers"]],
            list(service.QUESTION_CATEGORIES),
        )
        self.assertEqual(
            result["answers"][0]["answer"],
            "Answer for Object identification.",
        )
        self.assertEqual(self.runtime.received_image.mode, "RGB")
        self.assertEqual(len(self.runtime.received_questions), 5)
        self.assertNotIn("test-service-key", response.text)

    def test_inference_requires_bearer_authentication(self):
        response = self.client.post("/infer", json=self.payload)

        self.assertEqual(response.status_code, 401)
        self.assertNotIn("test-service-key", response.text)

    def test_health_remains_not_ready_if_model_startup_fails(self):
        app = service.create_app(
            runtime=StartupFailRuntime(),
            api_key="test-service-key",
        )

        with self.assertLogs("visionloop_lora_service", level="ERROR") as logs:
            with TestClient(app) as client:
                response = client.get("/health")

        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private startup details", response.text)
        self.assertNotIn("private startup details", "\n".join(logs.output))

    def test_health_stays_not_ready_when_service_key_is_missing(self):
        app = service.create_app(runtime=FakeRuntime(), api_key="")

        with TestClient(app) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 503)
        self.assertNotIn("test-service-key", response.text)

    def test_inference_rejects_bad_image_and_unknown_model(self):
        bad_image = dict(self.payload, image_base64="not-base64")
        bad_image_response = self.client.post(
            "/infer",
            json=bad_image,
            headers={"Authorization": "Bearer test-service-key"},
        )
        self.assertEqual(bad_image_response.status_code, 422)

        unknown_model = dict(self.payload, model="base-qwen")
        model_response = self.client.post(
            "/infer",
            json=unknown_model,
            headers={"Authorization": "Bearer test-service-key"},
        )
        self.assertEqual(model_response.status_code, 422)

    def test_inference_rejects_duplicate_question_categories(self):
        duplicate_questions = [dict(question) for question in self.payload["questions"]]
        duplicate_questions[-1]["category"] = duplicate_questions[0]["category"]
        response = self.client.post(
            "/infer",
            json=dict(self.payload, questions=duplicate_questions),
            headers={"Authorization": "Bearer test-service-key"},
        )

        self.assertEqual(response.status_code, 422)

    def test_inference_stays_unavailable_until_model_and_adapter_are_ready(self):
        self.runtime.ready = False
        self.runtime.adapter_loaded = False
        app = service.create_app(runtime=self.runtime, api_key="test-service-key")

        with TestClient(app) as client:
            response = client.post(
                "/infer",
                json=self.payload,
                headers={"Authorization": "Bearer test-service-key"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Model and adapter are not ready.")

    def test_inference_runtime_errors_are_sanitized(self):
        runtime = FailingRuntime()
        app = service.create_app(runtime=runtime, api_key="test-service-key")

        with self.assertLogs("visionloop_lora_service", level="WARNING") as logs:
            with TestClient(app) as client:
                response = client.post(
                    "/infer",
                    json=self.payload,
                    headers={"Authorization": "Bearer test-service-key"},
                )

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"], "Remote model inference failed.")
        self.assertNotIn("private model or credential details", response.text)
        self.assertNotIn("private model or credential details", "\n".join(logs.output))

    def test_adapter_archive_is_safely_extracted_and_revision_checked(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "adapter.zip"
            cache_path = root / "cache"
            self.write_adapter_archive(archive_path)

            extracted_path = service.extract_adapter_archive(archive_path, cache_path)

            self.assertTrue((extracted_path / "adapter_config.json").is_file())
            self.assertTrue((extracted_path / "adapter_model.safetensors").is_file())
            self.assertEqual(
                {path.name for path in extracted_path.iterdir()},
                service.EXPECTED_ADAPTER_FILES,
            )
            self.assertEqual(
                service.extract_adapter_archive(archive_path, cache_path),
                extracted_path,
            )

    def test_adapter_archive_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "unsafe.zip"
            self.write_adapter_archive(archive_path, include_traversal=True)

            with self.assertRaisesRegex(ValueError, "unsafe entry"):
                service.extract_adapter_archive(archive_path, root / "cache")
            self.assertFalse((root / "escaped.txt").exists())

    @staticmethod
    def write_adapter_archive(archive_path, include_traversal=False):
        adapter_config = {
            "base_model_name_or_path": (
                "/root/.cache/huggingface/models--Qwen--Qwen2.5-VL-7B-Instruct/"
                f"snapshots/{service.BASE_MODEL_REVISION}"
            ),
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        }
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("adapter_config.json", json.dumps(adapter_config))
            archive.writestr("adapter_model.safetensors", b"test-weights")
            archive.writestr("README.md", "Adapter metadata")
            if include_traversal:
                archive.writestr("../escaped.txt", "unsafe")

    def test_synthetic_question_id_contract_supports_multiple_counting_questions(self):
        self.runtime.answers = {
            "scene-0000-q-001": "2",
            "scene-0000-q-002": "1",
            "scene-0000-q-006": "left",
        }
        response = self.client.post(
            "/infer",
            headers={"Authorization": "Bearer test-service-key"},
            json={
                "model": service.DEFAULT_MODEL_NAME,
                "image_base64": self.payload["image_base64"],
                "questions": [
                    {
                        "question_id": "scene-0000-q-001",
                        "category": "Object counting",
                        "question": "How many workers are visible?",
                    },
                    {
                        "question_id": "scene-0000-q-002",
                        "category": "Object counting",
                        "question": "How many visible workers are wearing hard hats?",
                    },
                    {
                        "question_id": "scene-0000-q-006",
                        "category": "Spatial relationships",
                        "question": "Where are the visible fire extinguishers positioned?",
                    },
                ],
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["answers"],
            [
                {
                    "question_id": "scene-0000-q-001",
                    "category": "Object counting",
                    "answer": "2",
                },
                {
                    "question_id": "scene-0000-q-002",
                    "category": "Object counting",
                    "answer": "1",
                },
                {
                    "question_id": "scene-0000-q-006",
                    "category": "Spatial relationships",
                    "answer": "left",
                },
            ],
        )

    def test_synthetic_question_id_contract_rejects_partial_ids_and_invalid_categories(self):
        partial_resp = self.client.post(
            "/infer",
            headers={"Authorization": "Bearer test-service-key"},
            json={
                "model": service.DEFAULT_MODEL_NAME,
                "image_base64": self.payload["image_base64"],
                "questions": [
                    {
                        "question_id": "q-1",
                        "category": "Object counting",
                        "question": "How many workers?",
                    },
                    {
                        "category": "Object counting",
                        "question": "Missing question_id",
                    },
                ],
            },
        )
        self.assertEqual(partial_resp.status_code, 422)

        bad_cat_resp = self.client.post(
            "/infer",
            headers={"Authorization": "Bearer test-service-key"},
            json={
                "model": service.DEFAULT_MODEL_NAME,
                "image_base64": self.payload["image_base64"],
                "questions": [
                    {
                        "question_id": "q-1",
                        "category": "workers",
                        "question": "Invalid synthetic category",
                    }
                ],
            },
        )
        self.assertEqual(bad_cat_resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
