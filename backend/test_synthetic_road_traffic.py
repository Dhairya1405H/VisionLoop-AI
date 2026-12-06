import hashlib
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "test-only")

from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.auth import UserPublic
from backend.synthetic_evaluation import ModelAdapterStatus
from backend.synthetic_road_traffic import (
    RoadTrafficGenerationRequest,
    RoadTrafficSceneSpec,
    generate_road_traffic_dataset,
)


class _MockRoadTrafficAdapter:
    model_id = "base_qwen"
    model_name = "Base Qwen"
    provider = "mock"
    provider_model = "qwen2.5vl:7b"

    def check_availability(self):
        return ModelAdapterStatus(
            model_id=self.model_id,
            model_name=self.model_name,
            provider=self.provider,
            provider_model=self.provider_model,
            available=True,
        )

    def answer_questions(self, image_bytes: bytes, questions):
        return {
            item.question.question_id: item.question.reference_answer
            for item in questions
        }


class RoadTrafficSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.road_dir = Path(self.temp_dir.name) / "road_traffic"
        self.industrial_dir = Path(self.temp_dir.name) / "industrial"
        self.runs_path = Path(self.temp_dir.name) / "runs.json"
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

    @staticmethod
    def detailed_spec():
        return RoadTrafficSceneSpec.model_validate(
            {
                "vehicles": [
                    {"vehicle_type": "car", "color": "red", "lane": "left_lane", "visible": True},
                    {"vehicle_type": "bus", "color": "yellow", "lane": "right_lane", "visible": False},
                ],
                "pedestrians": [
                    {"location": "left_crosswalk", "crossing": True, "visible": True},
                    {"location": "right_sidewalk", "crossing": False, "visible": False},
                ],
                "traffic_signal": {"state": "red", "position": "right", "visible": True},
                "road_signs": [
                    {"sign_type": "stop_sign", "position": "left", "visible": True},
                    {"sign_type": "speed_limit_40", "position": "right", "visible": False},
                ],
                "lane_markings": {"style": "double_yellow", "visible": True},
                "road_hazards": [
                    {"hazard_type": "pothole", "lane": "center_lane", "visible": True},
                    {"hazard_type": "construction_cone", "lane": "left_lane", "visible": False},
                ],
            }
        )

    def test_generates_deterministic_png_metadata_and_evidence(self):
        request = RoadTrafficGenerationRequest(
            count=1,
            seed=99,
            scene_specs=[self.detailed_spec()],
        )
        batch = generate_road_traffic_dataset(request, self.road_dir)
        scene = batch.scenes[0]
        batch_dir = self.road_dir / batch.batch_id
        image_path = batch_dir / scene.metadata.image_filename
        self.assertTrue(image_path.is_file())
        with Image.open(image_path) as img:
            self.assertEqual(img.format, "PNG")
            self.assertEqual(img.size, (960, 680))

        self.assertEqual(
            scene.metadata.image_sha256,
            hashlib.sha256(image_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(scene.metadata.image_family_id, "road_traffic_safety")

        answers = {q.question: q.reference_answer for q in scene.metadata.questions}
        self.assertEqual(answers["How many vehicles are visible?"], "1")
        self.assertEqual(answers["How many pedestrians are visible?"], "1")
        self.assertEqual(answers["What color is the visible traffic signal?"], "red")
        self.assertEqual(answers["Which road signs are visible?"], "stop sign")
        self.assertEqual(answers["What type of lane marking is visible?"], "double yellow")
        self.assertEqual(answers["How many road hazards are visible?"], "1")
        self.assertEqual(
            answers["Which road hazard is visible in the center lane?"],
            "pothole",
        )
        for q in scene.metadata.questions:
            self.assertEqual(q.review_status, "pending")
            self.assertEqual(q.evidence_object_ids, [e.object_id for e in q.evidence_visibility])

    def test_seed_reproducibility(self):
        req = RoadTrafficGenerationRequest(count=3, seed=2026)
        b1 = generate_road_traffic_dataset(req, self.road_dir / "a")
        b2 = generate_road_traffic_dataset(req, self.road_dir / "b")
        self.assertEqual(b1.batch_id, b2.batch_id)
        for s1, s2 in zip(b1.scenes, b2.scenes):
            self.assertEqual(s1.metadata.model_dump(mode="json"), s2.metadata.model_dump(mode="json"))

    def test_road_traffic_registry_review_edit_and_evaluation_workflow(self):
        road_patch = patch.object(main, "ROAD_TRAFFIC_DATASET_DIRECTORY", self.road_dir)
        ind_patch = patch.object(main, "SYNTHETIC_DATASET_DIRECTORY", self.industrial_dir)
        runs_patch = patch.object(main, "SYNTHETIC_EVALUATION_RUNS_PATH", self.runs_path)
        road_patch.start()
        ind_patch.start()
        runs_patch.start()
        self.addCleanup(road_patch.stop)
        self.addCleanup(ind_patch.stop)
        self.addCleanup(runs_patch.stop)

        client = TestClient(main.app)
        families = client.get("/synthetic-datasets/image-families").json()
        self.assertEqual(
            {item["family_id"] for item in families},
            {"industrial_safety", "road_traffic_safety"},
        )

        gen_resp = client.post(
            "/synthetic-datasets/road-traffic-safety/generate",
            json={"count": 1, "seed": 2026},
        )
        self.assertEqual(gen_resp.status_code, 201)
        batch = gen_resp.json()
        scene = batch["scenes"][0]["metadata"]
        bid = scene["batch_id"]
        sid = scene["scene_id"]
        qid = scene["questions"][0]["question_id"]

        self.assertEqual(
            len(client.get("/synthetic-datasets/road-traffic-safety/scenes").json()),
            1,
        )
        self.assertEqual(
            client.get(f"/synthetic-datasets/road-traffic-safety/{bid}/{sid}").status_code,
            200,
        )
        img_resp = client.get(f"/synthetic-datasets/road-traffic-safety/{bid}/{sid}/image")
        self.assertEqual(img_resp.status_code, 200)
        self.assertEqual(img_resp.headers["content-type"], "image/png")

        # Edit pending reference answer -> stays pending, records audit entry
        corrected_answer = str(int(scene["questions"][0]["reference_answer"]) + 1)
        edit_resp = client.put(
            f"/synthetic-datasets/road-traffic-safety/{bid}/{sid}/questions/{qid}/reference",
            json={
                "reference_answer": corrected_answer,
                "reviewer_id": "traffic-qa",
                "notes": "Corrected visible vehicle count after inspecting both lanes.",
            },
        )
        self.assertEqual(edit_resp.status_code, 200)

        # Approve reference -> appears in approved-references and can be evaluated
        approve_resp = client.post(
            f"/synthetic-datasets/road-traffic-safety/{bid}/{sid}/questions/{qid}/review",
            json={
                "decision": "approve",
                "reviewer_id": "traffic-qa",
                "notes": "Verified corrected vehicle count against the road traffic image.",
                "evidence_checked": True,
            },
        )
        self.assertEqual(approve_resp.status_code, 200)

        approved = client.get("/synthetic-datasets/road-traffic-safety/approved-references").json()
        self.assertEqual(len(approved), 1)
        self.assertEqual(approved[0]["question"]["question_id"], qid)
        self.assertEqual(
            len(client.get("/synthetic-datasets/road-traffic-safety/reviews").json()),
            2,
        )

        # Run evaluation on road_traffic_safety without touching industrial_safety
        with patch(
            "backend.synthetic_evaluation.default_model_adapter_registry",
            return_value={"base_qwen": _MockRoadTrafficAdapter()},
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
        run_data = eval_resp.json()
        self.assertEqual(run_data["dataset_family"], "road_traffic_safety")
        self.assertEqual(run_data["model_summaries"][0]["normalized_accuracy"], 1.0)

    def test_switching_between_families_keeps_batches_and_scenes_isolated(self):
        road_patch = patch.object(main, "ROAD_TRAFFIC_DATASET_DIRECTORY", self.road_dir)
        ind_patch = patch.object(main, "SYNTHETIC_DATASET_DIRECTORY", self.industrial_dir)
        road_patch.start()
        ind_patch.start()
        self.addCleanup(road_patch.stop)
        self.addCleanup(ind_patch.stop)

        client = TestClient(main.app)

        ind_gen = client.post(
            "/synthetic-datasets/industrial-safety/generate",
            json={"count": 1, "seed": 101},
        )
        self.assertEqual(ind_gen.status_code, 201)
        ind_meta = ind_gen.json()["scenes"][0]["metadata"]

        road_gen = client.post(
            "/synthetic-datasets/road-traffic-safety/generate",
            json={"count": 1, "seed": 202},
        )
        self.assertEqual(road_gen.status_code, 201)
        road_meta = road_gen.json()["scenes"][0]["metadata"]

        ind_scenes = client.get("/synthetic-datasets/industrial-safety/scenes").json()
        road_scenes = client.get("/synthetic-datasets/road-traffic-safety/scenes").json()
        self.assertEqual(len(ind_scenes), 1)
        self.assertEqual(len(road_scenes), 1)
        self.assertEqual(ind_scenes[0]["image_family_id"], "industrial_safety")
        self.assertEqual(road_scenes[0]["image_family_id"], "road_traffic_safety")

        # Cross-family scene lookups must 404
        self.assertEqual(
            client.get(
                f"/synthetic-datasets/road-traffic-safety/{ind_meta['batch_id']}/{ind_meta['scene_id']}"
            ).status_code,
            404,
        )
        self.assertEqual(
            client.get(
                f"/synthetic-datasets/industrial-safety/{road_meta['batch_id']}/{road_meta['scene_id']}"
            ).status_code,
            404,
        )


if __name__ == "__main__":
    unittest.main()
