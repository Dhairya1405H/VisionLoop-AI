import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "test-only")

from fastapi.testclient import TestClient

from backend import main
from backend.synthetic_industrial_safety import (
    SyntheticGenerationRequest,
    generate_synthetic_dataset,
)


class AuthAndRBACTests(unittest.TestCase):
    def setUp(self):
        main.app.dependency_overrides.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.users_path = Path(self.temp_dir.name) / "users.json"
        self.sessions_path = Path(self.temp_dir.name) / "sessions.json"
        self.synth_dir = Path(self.temp_dir.name) / "synthetic"
        self.runs_path = Path(self.temp_dir.name) / "runs.json"

        for attr, val in (
            ("USERS_STORAGE_PATH", self.users_path),
            ("SESSIONS_STORAGE_PATH", self.sessions_path),
            ("SYNTHETIC_DATASET_DIRECTORY", self.synth_dir),
            ("SYNTHETIC_EVALUATION_RUNS_PATH", self.runs_path),
        ):
            p = patch.object(main, attr, val)
            p.start()
            self.addCleanup(p.stop)

        self.client = TestClient(main.app)

    def test_first_run_setup_scrypt_hashing_and_no_secret_leaks(self):
        status = self.client.get("/auth/status")
        self.assertEqual(status.status_code, 200)
        self.assertTrue(status.json()["setup_required"])
        self.assertFalse(status.json()["authenticated"])

        setup_resp = self.client.post(
            "/auth/setup-admin",
            json={
                "username": "admin.user",
                "display_name": "Lead Admin",
                "password": "StrongPassword!123",
            },
        )
        self.assertEqual(setup_resp.status_code, 201)
        body = setup_resp.json()
        self.assertIn("access_token", body)
        self.assertEqual(body["user"]["role"], "admin")
        self.assertNotIn("password", json.dumps(body))
        self.assertNotIn("password_hash", json.dumps(body))

        # Password stored on disk must be scrypt-hashed, never plaintext
        stored = json.loads(self.users_path.read_text(encoding="utf-8"))
        self.assertEqual(len(stored), 1)
        self.assertTrue(stored[0]["password_hash"].startswith("scrypt$"))
        self.assertNotIn("StrongPassword!123", self.users_path.read_text(encoding="utf-8"))

        # Second setup-admin call must be rejected with 409
        repeat_setup = self.client.post(
            "/auth/setup-admin",
            json={
                "username": "second.admin",
                "display_name": "Second",
                "password": "AnotherPassword!123",
            },
        )
        self.assertEqual(repeat_setup.status_code, 409)

    def test_unauthorized_forbidden_rbac_and_session_lifecycle(self):
        batch = generate_synthetic_dataset(
            SyntheticGenerationRequest(count=1, seed=2026),
            self.synth_dir,
        )
        meta = batch.scenes[0].metadata
        qid = meta.questions[0].question_id
        review_url = f"/synthetic-datasets/industrial-safety/{meta.batch_id}/{meta.scene_id}/questions/{qid}/review"
        edit_url = f"/synthetic-datasets/industrial-safety/{meta.batch_id}/{meta.scene_id}/questions/{qid}/reference"

        # Unauthenticated calls to protected routes -> 401
        self.assertEqual(self.client.get("/auth/me").status_code, 401)
        self.assertEqual(self.client.get("/auth/users").status_code, 401)
        self.assertEqual(
            self.client.post(
                "/synthetic-datasets/industrial-safety/generate",
                json={"count": 1, "seed": 1},
            ).status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                review_url,
                json={
                    "decision": "approve",
                    "reviewer_id": "spoofed",
                    "notes": "Unauthenticated approval attempt must be rejected.",
                    "evidence_checked": True,
                },
            ).status_code,
            401,
        )
        self.assertEqual(
            self.client.put(
                edit_url,
                json={
                    "reference_answer": "9",
                    "reviewer_id": "spoofed",
                    "notes": "Unauthenticated edit attempt must be rejected.",
                },
            ).status_code,
            401,
        )

        # Setup admin
        admin_token = self.client.post(
            "/auth/setup-admin",
            json={
                "username": "root.admin",
                "display_name": "Root Admin",
                "password": "AdminSecret!2026",
            },
        ).json()["access_token"]
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        # Admin creates a reviewer account
        create_rev = self.client.post(
            "/auth/users",
            headers=admin_headers,
            json={
                "username": "qa.reviewer",
                "display_name": "QA Reviewer",
                "role": "reviewer",
                "password": "ReviewerSecret!2026",
            },
        )
        self.assertEqual(create_rev.status_code, 201)

        # Reviewer logs in
        bad_login = self.client.post(
            "/auth/login",
            json={"username": "qa.reviewer", "password": "wrong-password"},
        )
        self.assertEqual(bad_login.status_code, 401)

        rev_login = self.client.post(
            "/auth/login",
            json={"username": "qa.reviewer", "password": "ReviewerSecret!2026"},
        )
        self.assertEqual(rev_login.status_code, 200)
        rev_token = rev_login.json()["access_token"]
        rev_headers = {"Authorization": f"Bearer {rev_token}"}

        # Reviewer cannot access admin-only routes -> 403 Forbidden
        self.assertEqual(self.client.get("/auth/users", headers=rev_headers).status_code, 403)
        self.assertEqual(
            self.client.put(
                edit_url,
                headers=rev_headers,
                json={
                    "reference_answer": "9",
                    "reviewer_id": "qa.reviewer",
                    "notes": "Reviewer should be forbidden from editing reference answers.",
                },
            ).status_code,
            403,
        )

        # Reviewer CAN submit a review; reviewer_id is bound to authenticated username
        rev_submit = self.client.post(
            review_url,
            headers=rev_headers,
            json={
                "decision": "reject",
                "reviewer_id": "someone.else",
                "notes": "Rejected during authenticated reviewer inspection.",
                "evidence_checked": False,
            },
        )
        self.assertEqual(rev_submit.status_code, 200)
        q_after = next(
            q for q in rev_submit.json()["questions"] if q["question_id"] == qid
        )
        self.assertEqual(q_after["review_history"][0]["reviewer_id"], "qa.reviewer")

        # Admin CAN edit the rejected reference answer -> 200 OK
        admin_edit = self.client.put(
            edit_url,
            headers=admin_headers,
            json={
                "reference_answer": "2",
                "reviewer_id": "root.admin",
                "notes": "Admin corrected the rejected reference answer after inspection.",
            },
        )
        self.assertEqual(admin_edit.status_code, 200)

        # Session restoration and logout
        me_resp = self.client.get("/auth/me", headers=rev_headers)
        self.assertEqual(me_resp.status_code, 200)
        self.assertEqual(me_resp.json()["username"], "qa.reviewer")

        logout_resp = self.client.post("/auth/logout", headers=rev_headers)
        self.assertEqual(logout_resp.status_code, 200)
        self.assertEqual(self.client.get("/auth/me", headers=rev_headers).status_code, 401)

        # Cannot deactivate last active admin -> 409
        deactivate_last = self.client.put(
            "/auth/users/root.admin",
            headers=admin_headers,
            json={"active": False},
        )
        self.assertEqual(deactivate_last.status_code, 409)


if __name__ == "__main__":
    unittest.main()
