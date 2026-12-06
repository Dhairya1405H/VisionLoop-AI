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
from backend.synthetic_industrial_safety import (
    SyntheticGenerationRequest,
    SyntheticSceneSpec,
    generate_synthetic_dataset,
)


class SyntheticIndustrialSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.output_directory = Path(self.temporary_directory.name) / "synthetic"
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
    def detailed_scene_spec():
        return SyntheticSceneSpec.model_validate(
            {
                "workers": [
                    {
                        "position": "left",
                        "wears_helmet": True,
                        "wears_safety_vest": True,
                        "visible": True,
                    },
                    {
                        "position": "center",
                        "wears_helmet": False,
                        "wears_safety_vest": False,
                        "visible": True,
                    },
                    {
                        "position": "right",
                        "wears_helmet": True,
                        "wears_safety_vest": True,
                        "visible": False,
                    },
                ],
                "fire_extinguishers": [
                    {"position": "left", "visible": True},
                    {"position": "right", "visible": False},
                ],
                "hazards": [
                    {
                        "hazard_type": "oil_spill",
                        "position": "left",
                        "visible": True,
                    },
                    {
                        "hazard_type": "exposed_cable",
                        "position": "center",
                        "visible": False,
                    },
                    {
                        "hazard_type": "blocked_aisle",
                        "position": "right",
                        "visible": True,
                    },
                ],
            }
        )

    def test_creates_png_and_independent_metadata_with_consistent_answers(self):
        request = SyntheticGenerationRequest(
            count=1,
            seed=42,
            scene_specs=[self.detailed_scene_spec()],
        )

        batch = generate_synthetic_dataset(request, self.output_directory)

        result = batch.scenes[0]
        batch_directory = self.output_directory / batch.batch_id
        image_path = batch_directory / result.metadata.image_filename
        metadata_path = batch_directory / f"{result.metadata.scene_id}.json"
        self.assertTrue(image_path.is_file())
        self.assertTrue(metadata_path.is_file())

        with Image.open(image_path) as generated_image:
            self.assertEqual(generated_image.format, "PNG")
            self.assertEqual(
                generated_image.size,
                (result.metadata.image_width, result.metadata.image_height),
            )
            generated_image.verify()

        saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(
            saved_metadata,
            result.metadata.model_dump(mode="json"),
        )
        self.assertEqual(
            result.metadata.image_sha256,
            hashlib.sha256(image_path.read_bytes()).hexdigest(),
        )

        answers = {
            question.question: question.reference_answer
            for question in result.metadata.questions
        }
        self.assertEqual(answers["How many workers are visible?"], "2")
        self.assertEqual(
            answers["How many visible workers are wearing hard hats?"],
            "1",
        )
        self.assertEqual(
            answers["How many visible workers are wearing safety vests?"],
            "1",
        )
        self.assertEqual(answers["How many fire extinguishers are visible?"], "1")
        self.assertEqual(answers["How many safety hazards are visible?"], "2")
        self.assertEqual(
            answers["Where are the visible fire extinguishers positioned?"],
            "left",
        )
        self.assertEqual(
            answers["Which safety hazard is visible in the left area?"],
            "oil spill",
        )
        self.assertEqual(
            answers["Which safety hazard is visible in the right area?"],
            "blocked aisle",
        )
        self.assertFalse(
            any(
                question.question.endswith("center area?")
                for question in result.metadata.questions
            )
        )

    def test_absent_objects_produce_zero_counts_and_no_hallucinated_details(self):
        request = SyntheticGenerationRequest(
            count=1,
            seed=7,
            scene_specs=[SyntheticSceneSpec()],
        )

        batch = generate_synthetic_dataset(request, self.output_directory)

        answers = {
            question.question: question.reference_answer
            for question in batch.scenes[0].metadata.questions
        }
        self.assertEqual(answers["How many workers are visible?"], "0")
        self.assertEqual(
            answers["How many visible workers are wearing hard hats?"],
            "0",
        )
        self.assertEqual(answers["How many fire extinguishers are visible?"], "0")
        self.assertEqual(answers["How many safety hazards are visible?"], "0")
        self.assertEqual(
            answers["Where are the visible fire extinguishers positioned?"],
            "none",
        )
        self.assertEqual(len(batch.scenes[0].metadata.questions), 6)
        self.assertTrue(
            all(
                question.evidence_object_ids == []
                for question in batch.scenes[0].metadata.questions
            )
        )

    def test_seed_reproduces_identical_images_and_metadata(self):
        request = SyntheticGenerationRequest(count=5, seed=2026)
        first_directory = self.output_directory / "first"
        second_directory = self.output_directory / "second"

        first = generate_synthetic_dataset(request, first_directory)
        second = generate_synthetic_dataset(request, second_directory)

        self.assertEqual(first.batch_id, second.batch_id)
        for first_scene, second_scene in zip(first.scenes, second.scenes):
            self.assertEqual(
                first_scene.metadata.model_dump(mode="json"),
                second_scene.metadata.model_dump(mode="json"),
            )
            first_batch = first_directory / first.batch_id
            second_batch = second_directory / second.batch_id
            self.assertEqual(
                (first_batch / first_scene.metadata.image_filename).read_bytes(),
                (second_batch / second_scene.metadata.image_filename).read_bytes(),
            )
            self.assertEqual(
                (first_batch / f"{first_scene.metadata.scene_id}.json").read_bytes(),
                (second_batch / f"{second_scene.metadata.scene_id}.json").read_bytes(),
            )

    def test_generation_api_serves_saved_files_without_touching_existing_records(self):
        dataset_before = main.DATASET_STORAGE_PATH.read_bytes()
        evaluations_before = main.EVALUATION_STORAGE_PATH.read_bytes()
        output_patcher = patch.object(
            main,
            "SYNTHETIC_DATASET_DIRECTORY",
            self.output_directory,
        )
        output_patcher.start()
        self.addCleanup(output_patcher.stop)
        client = TestClient(main.app)

        response = client.post(
            "/synthetic-datasets/industrial-safety/generate",
            json={
                "count": 1,
                "seed": 42,
                "scene_specs": [self.detailed_scene_spec().model_dump(mode="json")],
            },
        )

        self.assertEqual(response.status_code, 201)
        generated = response.json()
        scene = generated["scenes"][0]
        self.assertEqual(generated["dataset"], "industrial_safety")
        self.assertEqual(
            client.get(scene["metadata_url"]).json(),
            scene["metadata"],
        )
        image_response = client.get(scene["image_url"])
        self.assertEqual(image_response.status_code, 200)
        self.assertEqual(image_response.headers["content-type"], "image/png")
        self.assertEqual(
            image_response.content,
            (
                self.output_directory
                / generated["batch_id"]
                / scene["metadata"]["image_filename"]
            ).read_bytes(),
        )
        self.assertEqual(main.DATASET_STORAGE_PATH.read_bytes(), dataset_before)
        self.assertEqual(main.EVALUATION_STORAGE_PATH.read_bytes(), evaluations_before)

    def test_generation_api_rejects_mismatched_explicit_scene_count(self):
        output_patcher = patch.object(
            main,
            "SYNTHETIC_DATASET_DIRECTORY",
            self.output_directory,
        )
        output_patcher.start()
        self.addCleanup(output_patcher.stop)
        client = TestClient(main.app)

        response = client.post(
            "/synthetic-datasets/industrial-safety/generate",
            json={"count": 2, "seed": 1, "scene_specs": [{}]},
        )

        self.assertEqual(response.status_code, 422)

    def test_metadata_api_distinguishes_missing_scenes_from_corrupt_metadata(self):
        output_patcher = patch.object(
            main,
            "SYNTHETIC_DATASET_DIRECTORY",
            self.output_directory,
        )
        output_patcher.start()
        self.addCleanup(output_patcher.stop)
        client = TestClient(main.app)
        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=9),
            self.output_directory,
        )
        scene = batch.scenes[0].metadata

        missing = client.get(
            "/synthetic-datasets/industrial-safety/invalid-batch/scene-0000"
        )
        self.assertEqual(missing.status_code, 404)

        metadata_path = (
            self.output_directory / batch.batch_id / f"{scene.scene_id}.json"
        )
        metadata_path.write_text("{", encoding="utf-8")
        corrupt = client.get(
            f"/synthetic-datasets/industrial-safety/{batch.batch_id}/{scene.scene_id}"
        )
        self.assertEqual(corrupt.status_code, 500)
        self.assertEqual(
            corrupt.json()["detail"],
            "Synthetic scene metadata could not be read.",
        )

    def test_new_references_include_family_provenance_and_start_pending(self):
        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(
                count=1,
                seed=2026,
                scene_specs=[self.detailed_scene_spec()],
            ),
            self.output_directory,
        )

        metadata = batch.scenes[0].metadata
        self.assertEqual(metadata.image_family_name, "Industrial Safety & Equipment Inspection")
        self.assertEqual(
            metadata.application_scenario,
            "Workplace safety audits and equipment inspection.",
        )
        self.assertEqual(metadata.scene_type, "factory_floor")
        self.assertTrue(metadata.safety_context)
        question_ids = set()
        for question in metadata.questions:
            question_ids.add(question.question_id)
            self.assertEqual(question.review_status, "pending")
            self.assertEqual(question.review_history, [])
            self.assertEqual(question.scene_id, metadata.scene_id)
            self.assertEqual(question.generation_seed, metadata.seed)
            self.assertEqual(question.image_filename, metadata.image_filename)
            self.assertEqual(question.image_sha256, metadata.image_sha256)
            self.assertEqual(
                question.evidence_object_ids,
                [item.object_id for item in question.evidence_visibility],
            )
        self.assertEqual(len(question_ids), len(metadata.questions))

    def test_review_api_validates_approval_and_rejection_and_preserves_history(self):
        output_patcher = patch.object(
            main,
            "SYNTHETIC_DATASET_DIRECTORY",
            self.output_directory,
        )
        output_patcher.start()
        self.addCleanup(output_patcher.stop)
        client = TestClient(main.app)
        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=88),
            self.output_directory,
        )
        metadata = batch.scenes[0].metadata
        question_id = metadata.questions[0].question_id
        another_question_id = metadata.questions[1].question_id
        review_url = (
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/"
            f"{metadata.scene_id}/questions/{question_id}/review"
        )
        valid_notes = "Checked the visible objects against the reference answer."

        self.assertEqual(
            client.get(
                "/synthetic-datasets/industrial-safety/approved-references"
            ).json(),
            [],
        )
        missing_evidence_check = client.post(
            review_url,
            json={
                "decision": "approve",
                "reviewer_id": "reviewer-1",
                "notes": valid_notes,
            },
        )
        self.assertEqual(missing_evidence_check.status_code, 422)

        invalid_note = client.post(
            review_url,
            json={
                "decision": "reject",
                "reviewer_id": "reviewer-1",
                "notes": "wrong",
            },
        )
        self.assertEqual(invalid_note.status_code, 422)

        approved = client.post(
            review_url,
            json={
                "decision": "approve",
                "reviewer_id": "reviewer-1",
                "notes": valid_notes,
                "evidence_checked": True,
            },
        )
        self.assertEqual(approved.status_code, 200)
        approved_question = next(
            item
            for item in approved.json()["questions"]
            if item["question_id"] == question_id
        )
        self.assertEqual(approved_question["review_status"], "approved")
        self.assertEqual(len(approved_question["review_history"]), 1)
        self.assertTrue(approved_question["review_history"][0]["reviewed_at"])

        reject_url = (
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/"
            f"{metadata.scene_id}/questions/{another_question_id}/review"
        )
        rejected = client.post(
            reject_url,
            json={
                "decision": "reject",
                "reviewer_id": "reviewer-2",
                "notes": "The scene evidence does not support this reference.",
            },
        )
        self.assertEqual(rejected.status_code, 200)
        rejected_question = next(
            item
            for item in rejected.json()["questions"]
            if item["question_id"] == another_question_id
        )
        self.assertEqual(rejected_question["review_status"], "rejected")
        self.assertEqual(
            rejected_question["rejection_reason"],
            "The scene evidence does not support this reference.",
        )

        approved_references = client.get(
            "/synthetic-datasets/industrial-safety/approved-references"
        ).json()
        self.assertEqual(len(approved_references), 1)
        self.assertEqual(
            approved_references[0]["question"]["question_id"],
            question_id,
        )
        self.assertEqual(len(client.get(
            "/synthetic-datasets/industrial-safety/reviews"
        ).json()), 2)

        revoke_url = review_url
        revoked = client.post(
            revoke_url,
            json={
                "decision": "reject",
                "reviewer_id": "reviewer-3",
                "notes": "Second review found the reference answer unclear.",
            },
        )
        self.assertEqual(revoked.status_code, 200)
        revised_question = next(
            item
            for item in revoked.json()["questions"]
            if item["question_id"] == question_id
        )
        self.assertEqual(revised_question["review_status"], "rejected")
        self.assertEqual(len(revised_question["review_history"]), 2)
        self.assertEqual(
            client.get(
                "/synthetic-datasets/industrial-safety/approved-references"
            ).json(),
            [],
        )

    def test_phase_one_metadata_is_exposed_as_pending_without_rewriting_it(self):
        output_patcher = patch.object(
            main,
            "SYNTHETIC_DATASET_DIRECTORY",
            self.output_directory,
        )
        output_patcher.start()
        self.addCleanup(output_patcher.stop)
        client = TestClient(main.app)
        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=11),
            self.output_directory,
        )
        metadata = batch.scenes[0].metadata
        metadata_path = (
            self.output_directory
            / metadata.batch_id
            / f"{metadata.scene_id}.json"
        )
        legacy = metadata.model_dump(mode="json")
        legacy["schema_version"] = 1
        for field in (
            "image_family_id",
            "image_family_name",
            "application_scenario",
            "scene_type",
            "safety_context",
        ):
            legacy.pop(field)
        for question in legacy["questions"]:
            for field in (
                "question_id",
                "evidence_visibility",
                "image_filename",
                "image_sha256",
                "generation_seed",
                "scene_id",
                "review_status",
                "rejection_reason",
                "review_history",
            ):
                question.pop(field)
        metadata_path.write_text(json.dumps(legacy), encoding="utf-8")

        response = client.get(
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/{metadata.scene_id}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["schema_version"], 2)
        self.assertTrue(
            all(
                question["review_status"] == "pending"
                for question in response.json()["questions"]
            )
        )
        self.assertEqual(
            json.loads(metadata_path.read_text(encoding="utf-8"))["schema_version"],
            1,
        )

    def test_image_families_endpoint_returns_industrial_safety_registry(self):
        client = TestClient(main.app)

        response = client.get("/synthetic-datasets/image-families")

        self.assertEqual(response.status_code, 200)
        families = response.json()
        self.assertGreaterEqual(len(families), 2)
        by_id = {item["family_id"]: item for item in families}
        self.assertIn("industrial_safety", by_id)
        self.assertEqual(
            by_id["industrial_safety"]["image_family_name"],
            "Industrial Safety & Equipment Inspection",
        )

    def test_scene_counts_audit_trail_order_and_forged_approval_guard(self):
        output_patcher = patch.object(
            main,
            "SYNTHETIC_DATASET_DIRECTORY",
            self.output_directory,
        )
        output_patcher.start()
        self.addCleanup(output_patcher.stop)
        client = TestClient(main.app)
        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=123),
            self.output_directory,
        )
        metadata = batch.scenes[0].metadata
        q1_id = metadata.questions[0].question_id
        q2_id = metadata.questions[1].question_id
        q3_id = metadata.questions[2].question_id

        # Tamper q3 to claim approved with empty review_history; loader must treat it as pending.
        metadata_path = (
            self.output_directory
            / metadata.batch_id
            / f"{metadata.scene_id}.json"
        )
        tampered = json.loads(metadata_path.read_text(encoding="utf-8"))
        tampered["questions"][2]["review_status"] = "approved"
        metadata_path.write_text(json.dumps(tampered), encoding="utf-8")

        self.assertEqual(
            client.get("/synthetic-datasets/industrial-safety/approved-references").json(),
            [],
        )

        # Approve q1, reject q2, then reject q1 (audit trail must be newest-first: q1 reject, q2 reject, q1 approve).
        r1 = client.post(
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/{metadata.scene_id}/questions/{q1_id}/review",
            json={
                "decision": "approve",
                "reviewer_id": "inspector-a",
                "notes": "Confirmed worker count directly from the generated PNG.",
                "evidence_checked": True,
            },
        )
        self.assertEqual(r1.status_code, 200)

        r2 = client.post(
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/{metadata.scene_id}/questions/{q2_id}/review",
            json={
                "decision": "reject",
                "reviewer_id": "inspector-b",
                "notes": "Hard hat count requires closer inspection of occluded worker.",
                "evidence_checked": False,
            },
        )
        self.assertEqual(r2.status_code, 200)

        r3 = client.post(
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/{metadata.scene_id}/questions/{q1_id}/review",
            json={
                "decision": "reject",
                "reviewer_id": "inspector-c",
                "notes": "Superseded previous approval after secondary audit check.",
                "evidence_checked": True,
            },
        )
        self.assertEqual(r3.status_code, 200)

        summaries = client.get("/synthetic-datasets/industrial-safety/scenes").json()
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["approved_count"], 0)
        self.assertEqual(summaries[0]["rejected_count"], 2)
        self.assertEqual(
            summaries[0]["pending_count"],
            len(metadata.questions) - 2,
        )

        reviews = client.get("/synthetic-datasets/industrial-safety/reviews").json()
        self.assertEqual(
            [(item["question_id"], item["review"]["reviewer_id"]) for item in reviews],
            [
                (q1_id, "inspector-c"),
                (q2_id, "inspector-b"),
                (q1_id, "inspector-a"),
            ],
        )
        self.assertEqual(
            client.get("/synthetic-datasets/industrial-safety/approved-references").json(),
            [],
        )

    def test_edit_reference_answer_workflow_and_validation(self):
        output_patcher = patch.object(
            main,
            "SYNTHETIC_DATASET_DIRECTORY",
            self.output_directory,
        )
        output_patcher.start()
        self.addCleanup(output_patcher.stop)
        client = TestClient(main.app)
        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=2026),
            self.output_directory,
        )
        metadata = batch.scenes[0].metadata
        question = metadata.questions[0]
        original_answer = question.reference_answer
        original_evidence_ids = list(question.evidence_object_ids)
        original_evidence_vis = [item.model_dump() for item in question.evidence_visibility]

        edit_url = (
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/"
            f"{metadata.scene_id}/questions/{question.question_id}/reference"
        )
        review_url = (
            f"/synthetic-datasets/industrial-safety/{metadata.batch_id}/"
            f"{metadata.scene_id}/questions/{question.question_id}/review"
        )

        # Reject invalid notes (too short) and unchanged answer
        self.assertEqual(
            client.put(
                edit_url,
                json={
                    "reference_answer": "2",
                    "reviewer_id": "editor-1",
                    "notes": "short",
                },
            ).status_code,
            422,
        )
        self.assertEqual(
            client.put(
                edit_url,
                json={
                    "reference_answer": original_answer,
                    "reviewer_id": "editor-1",
                    "notes": "Keeping the exact same reference answer should fail validation.",
                },
            ).status_code,
            422,
        )

        # 1. Edit pending question -> updates answer, preserves evidence, stays pending, appends audit entry
        edited_resp = client.put(
            edit_url,
            json={
                "reference_answer": "2",
                "reviewer_id": "editor-1",
                "notes": "Corrected visible worker count after inspecting the full factory scene.",
            },
        )
        self.assertEqual(edited_resp.status_code, 200)
        edited_q = next(
            q for q in edited_resp.json()["questions"] if q["question_id"] == question.question_id
        )
        self.assertEqual(edited_q["reference_answer"], "2")
        self.assertEqual(edited_q["review_status"], "pending")
        self.assertEqual(edited_q["evidence_object_ids"], original_evidence_ids)
        self.assertEqual(edited_q["evidence_visibility"], original_evidence_vis)
        self.assertEqual(len(edited_q["review_history"]), 1)
        self.assertEqual(edited_q["review_history"][0]["decision"], "edited")
        self.assertEqual(edited_q["review_history"][0]["previous_reference_answer"], original_answer)
        self.assertEqual(edited_q["review_history"][0]["updated_reference_answer"], "2")
        self.assertEqual(
            client.get("/synthetic-datasets/industrial-safety/approved-references").json(),
            [],
        )

        # 2. Approve the edited question -> succeeds; direct edit on approved question must fail with 409
        approve_resp = client.post(
            review_url,
            json={
                "decision": "approve",
                "reviewer_id": "reviewer-1",
                "notes": "Confirmed corrected worker count against visible evidence.",
                "evidence_checked": True,
            },
        )
        self.assertEqual(approve_resp.status_code, 200)

        blocked_edit = client.put(
            edit_url,
            json={
                "reference_answer": "3",
                "reviewer_id": "editor-2",
                "notes": "Attempting to edit an already approved reference directly.",
            },
        )
        self.assertEqual(blocked_edit.status_code, 409)

        # 3. Reject first, then edit -> resets review_status to pending and clears rejection_reason
        reject_resp = client.post(
            review_url,
            json={
                "decision": "reject",
                "reviewer_id": "reviewer-2",
                "notes": "Rejected so the reference answer can be corrected again.",
                "evidence_checked": True,
            },
        )
        self.assertEqual(reject_resp.status_code, 200)

        re_edit_resp = client.put(
            edit_url,
            json={
                "reference_answer": "1",
                "reviewer_id": "editor-2",
                "notes": "Restored verified count after rejecting previous approved answer.",
            },
        )
        self.assertEqual(re_edit_resp.status_code, 200)
        re_edited_q = next(
            q for q in re_edit_resp.json()["questions"] if q["question_id"] == question.question_id
        )
        self.assertEqual(re_edited_q["reference_answer"], "1")
        self.assertEqual(re_edited_q["review_status"], "pending")
        self.assertIsNone(re_edited_q["rejection_reason"])
        self.assertEqual(len(re_edited_q["review_history"]), 4)
        self.assertEqual(
            len(client.get("/synthetic-datasets/industrial-safety/reviews").json()),
            4,
        )


if __name__ == "__main__":
    unittest.main()
