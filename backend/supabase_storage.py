from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request as URLRequest, urlopen


class SupabaseStorageError(RuntimeError):
    """Raised when a Supabase PostgREST or Storage operation fails."""


def get_supabase_config() -> tuple[str, str] | None:
    """Return (supabase_url, secret_key) when both env vars are configured."""
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    secret_key = os.getenv("SUPABASE_SECRET_KEY", "").strip()
    if not url or not secret_key:
        return None
    return url, secret_key


def is_supabase_enabled() -> bool:
    """Return True when Supabase environment credentials are configured."""
    return get_supabase_config() is not None


def _require_config() -> tuple[str, str]:
    config = get_supabase_config()
    if config is None:
        raise SupabaseStorageError(
            "SUPABASE_URL and SUPABASE_SECRET_KEY must be configured."
        )
    return config


def _rest_request(
    method: str,
    table_or_path: str,
    *,
    query: dict[str, str] | list[tuple[str, str]] | None = None,
    body: object | None = None,
    prefer: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> object:
    base_url, secret_key = _require_config()
    url = f"{base_url}/rest/v1/{table_or_path.lstrip('/')}"
    if query:
        url = f"{url}?{urlencode(query)}"

    headers = {
        "apikey": secret_key,
        "Authorization": f"Bearer {secret_key}",
        "Accept": "application/json",
    }
    data: bytes | None = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    if prefer:
        headers["Prefer"] = prefer
    if extra_headers:
        headers.update(extra_headers)

    request = URLRequest(url, data=data, headers=headers, method=method.upper())
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            if not raw:
                return None
            return json.loads(raw.decode("utf-8"))
    except HTTPError as exc:
        raise SupabaseStorageError(
            f"Supabase REST {method.upper()} {table_or_path} failed (HTTP {exc.code})."
        ) from exc
    except (URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SupabaseStorageError(
            f"Supabase REST {method.upper()} {table_or_path} failed ({type(exc).__name__})."
        ) from exc


def _rest_get_all(
    table_or_path: str,
    *,
    query: dict[str, str] | None = None,
    page_size: int = 1000,
    max_pages: int = 1000,
) -> list[dict]:
    """Fetch all matching PostgREST rows across pages using Range headers."""
    if page_size <= 0 or max_pages <= 0:
        raise ValueError("page_size and max_pages must be positive.")

    all_rows: list[dict] = []
    offset = 0
    for _ in range(max_pages):
        end = offset + page_size - 1
        page = _rest_request(
            "GET",
            table_or_path,
            query=query,
            extra_headers={
                "Range-Unit": "items",
                "Range": f"{offset}-{end}",
            },
        )
        if not isinstance(page, list) or not page:
            break
        all_rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    else:
        raise SupabaseStorageError(
            f"Supabase REST GET {table_or_path} exceeded pagination safety limit ({max_pages} pages)."
        )
    return all_rows


def _is_storage_not_found_error(exc: HTTPError) -> bool:
    if exc.code == 404:
        return True
    if exc.code != 400:
        return False
    try:
        raw = exc.read()
        payload = json.loads(raw.decode("utf-8")) if raw else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    return (
        payload.get("code") == "NoSuchKey"
        or payload.get("error") == "not_found"
        or str(payload.get("statusCode")) == "404"
    )


def _storage_request(
    method: str,
    bucket: str,
    object_path: str,
    *,
    data: bytes | None = None,
    content_type: str | None = None,
    upsert: bool = False,
    timeout: float = 30.0,
) -> bytes:
    base_url, secret_key = _require_config()
    encoded_path = quote(object_path.lstrip("/"), safe="/")
    url = f"{base_url}/storage/v1/object/{quote(bucket, safe='')}/{encoded_path}"

    headers = {
        "apikey": secret_key,
        "Authorization": f"Bearer {secret_key}",
    }
    if content_type:
        headers["Content-Type"] = content_type
    if upsert:
        headers["x-upsert"] = "true"

    request = URLRequest(url, data=data, headers=headers, method=method.upper())
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except HTTPError as exc:
        if method.upper() == "GET" and _is_storage_not_found_error(exc):
            raise FileNotFoundError(
                f"Storage object not found: {bucket}/{object_path}"
            ) from exc
        raise SupabaseStorageError(
            f"Supabase Storage {method.upper()} {bucket}/{object_path} failed (HTTP {exc.code})."
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise SupabaseStorageError(
            f"Supabase Storage {method.upper()} {bucket}/{object_path} failed ({type(exc).__name__})."
        ) from exc


# ---------------------------------------------------------------------------
# Auth: users & sessions
# ---------------------------------------------------------------------------
def sb_read_users() -> list[dict]:
    return _rest_get_all(
        "users",
        query={"select": "*", "order": "created_at.asc"},
    )


def sb_upsert_users(users: list[dict]) -> None:
    if not users:
        return
    _rest_request(
        "POST",
        "users",
        query={"on_conflict": "user_id"},
        body=users,
        prefer="resolution=merge-duplicates,return=minimal",
    )


def sb_read_sessions() -> list[dict]:
    return _rest_get_all(
        "sessions",
        query={"select": "*", "order": "created_at.asc"},
    )


def sb_sync_sessions(sessions: list[dict]) -> None:
    existing = sb_read_sessions()
    keep_hashes = {item["token_hash"] for item in sessions}
    to_delete = [
        row["token_hash"]
        for row in existing
        if row.get("token_hash") not in keep_hashes
    ]
    for token_hash in to_delete:
        _rest_request(
            "DELETE",
            "sessions",
            query={"token_hash": f"eq.{token_hash}"},
            prefer="return=minimal",
        )
    if sessions:
        _rest_request(
            "POST",
            "sessions",
            query={"on_conflict": "token_hash"},
            body=sessions,
            prefer="resolution=merge-duplicates,return=minimal",
        )


# ---------------------------------------------------------------------------
# Uploaded Dataset & Legacy Evaluations
# ---------------------------------------------------------------------------
def sb_read_dataset_records() -> list[dict]:
    rows = _rest_get_all(
        "dataset_records",
        query={"select": "*", "order": "created_at.desc"},
    )
    records: list[dict] = []
    for row in rows:
        records.append(
            {
                "image_id": row["image_id"],
                "idempotency_key": row.get("idempotency_key"),
                "image_sha256": row.get("image_sha256"),
                "image_filename": row["image_filename"],
                "stored_image_path": f"uploads/{row['storage_path']}",
                "image_description": row["image_description"],
                "questions": row["questions"],
                "created_at": row["created_at"],
            }
        )
    return records


def sb_upsert_dataset_records(records: list[dict]) -> None:
    if not records:
        return
    rows = []
    for record in records:
        stored_path = str(record["stored_image_path"])
        object_path = stored_path.split("uploads/", 1)[-1]
        rows.append(
            {
                "image_id": record["image_id"],
                "idempotency_key": record.get("idempotency_key"),
                "image_sha256": record.get("image_sha256"),
                "image_filename": record["image_filename"],
                "storage_bucket": "uploaded-images",
                "storage_path": object_path,
                "image_description": record["image_description"],
                "questions": record["questions"],
                "created_at": record["created_at"],
            }
        )
    _rest_request(
        "POST",
        "dataset_records",
        query={"on_conflict": "image_id"},
        body=rows,
        prefer="resolution=merge-duplicates,return=minimal",
    )


def sb_upload_dataset_image(
    object_name: str, contents: bytes, content_type: str
) -> None:
    _storage_request(
        "POST",
        "uploaded-images",
        object_name,
        data=contents,
        content_type=content_type,
        upsert=True,
    )


def sb_download_dataset_image(object_name: str) -> bytes:
    return _storage_request("GET", "uploaded-images", object_name)


def sb_delete_storage_object(bucket: str, object_path: str) -> None:
    _storage_request("DELETE", bucket, object_path)


def sb_delete_dataset_image(object_name: str) -> None:
    sb_delete_storage_object("uploaded-images", object_name)


def sb_read_dataset_evaluations() -> list[dict]:
    return _rest_get_all(
        "dataset_evaluations",
        query={"select": "*", "order": "evaluated_at.desc"},
    )


def sb_upsert_dataset_evaluations(items: list[dict]) -> None:
    if not items:
        return
    _rest_request(
        "POST",
        "dataset_evaluations",
        query={"on_conflict": "evaluation_id"},
        body=items,
        prefer="resolution=merge-duplicates,return=minimal",
    )


# ---------------------------------------------------------------------------
# Synthetic Scenes, Questions & Append-Only Review History
# ---------------------------------------------------------------------------
def _synthetic_object_path(dataset_family: str, batch_id: str, scene_id: str) -> str:
    return f"{dataset_family}/{batch_id}/{scene_id}.png"


def sb_save_synthetic_scene(
    dataset_family: str,
    metadata_dict: dict,
    image_bytes: bytes,
    generator_version: int,
    *,
    upload_image: bool = True,
) -> None:
    batch_id = metadata_dict["batch_id"]
    scene_id = metadata_dict["scene_id"]
    storage_path = _synthetic_object_path(dataset_family, batch_id, scene_id)

    if upload_image:
        _storage_request(
            "POST",
            "synthetic-images",
            storage_path,
            data=image_bytes,
            content_type="image/png",
            upsert=True,
        )

    try:
        scene_payload = {
            k: v for k, v in metadata_dict.items() if k != "questions"
        }
        scene_row = {
            "dataset_family": dataset_family,
            "batch_id": batch_id,
            "scene_id": scene_id,
            "image_family_name": metadata_dict["image_family_name"],
            "application_scenario": metadata_dict["application_scenario"],
            "scene_type": metadata_dict["scene_type"],
            "safety_context": metadata_dict["safety_context"],
            "generation_seed": metadata_dict["seed"],
            "generator_version": generator_version,
            "image_filename": metadata_dict["image_filename"],
            "image_sha256": metadata_dict["image_sha256"],
            "storage_bucket": "synthetic-images",
            "storage_path": storage_path,
            "metadata": scene_payload,
        }
        _rest_request(
            "POST",
            "synthetic_scenes",
            query={"on_conflict": "dataset_family,batch_id,scene_id"},
            body=[scene_row],
            prefer="resolution=merge-duplicates,return=minimal",
        )

        question_rows = [
            {
                "dataset_family": dataset_family,
                "batch_id": batch_id,
                "scene_id": scene_id,
                "question_id": q["question_id"],
                "category": q["category"],
                "question": q["question"],
                "reference_answer": q["reference_answer"],
                "evidence_object_ids": q["evidence_object_ids"],
                "evidence_visibility": q["evidence_visibility"],
                "image_filename": q["image_filename"],
                "image_sha256": q["image_sha256"],
                "generation_seed": q["generation_seed"],
                "review_status": q.get("review_status", "pending"),
                "rejection_reason": q.get("rejection_reason"),
            }
            for q in metadata_dict.get("questions", [])
        ]
        if question_rows:
            _rest_request(
                "POST",
                "synthetic_questions",
                query={"on_conflict": "dataset_family,batch_id,scene_id,question_id"},
                body=question_rows,
                prefer="resolution=merge-duplicates,return=minimal",
            )
    except Exception:
        if upload_image:
            try:
                sb_delete_storage_object("synthetic-images", storage_path)
            except Exception:
                pass
        raise


def _assemble_scene_metadata(
    scene_row: dict,
    question_rows: list[dict],
    history_rows: list[dict],
) -> dict:
    history_by_qid: dict[str, list[dict]] = {}
    for h in history_rows:
        qid = h["question_id"]
        history_by_qid.setdefault(qid, []).append(
            {
                "reviewer_id": h["reviewer_id"],
                "reviewed_at": h["reviewed_at"],
                "decision": h["decision"],
                "notes": h["notes"],
                "evidence_checked": h["evidence_checked"],
                "rejection_reason": h.get("rejection_reason"),
                "previous_reference_answer": h.get("previous_reference_answer"),
                "updated_reference_answer": h.get("updated_reference_answer"),
            }
        )

    questions = []
    for q in question_rows:
        questions.append(
            {
                "question_id": q["question_id"],
                "category": q["category"],
                "question": q["question"],
                "reference_answer": q["reference_answer"],
                "evidence_object_ids": q["evidence_object_ids"],
                "evidence_visibility": q["evidence_visibility"],
                "image_filename": q["image_filename"],
                "image_sha256": q["image_sha256"],
                "generation_seed": q["generation_seed"],
                "scene_id": q["scene_id"],
                "review_status": q["review_status"],
                "rejection_reason": q.get("rejection_reason"),
                "review_history": history_by_qid.get(q["question_id"], []),
            }
        )

    assembled = dict(scene_row["metadata"])
    assembled["questions"] = questions
    return assembled


def sb_read_synthetic_scene(
    dataset_family: str,
    batch_id: str,
    scene_id: str,
) -> dict | None:
    scenes = _rest_request(
        "GET",
        "synthetic_scenes",
        query={
            "select": "*",
            "dataset_family": f"eq.{dataset_family}",
            "batch_id": f"eq.{batch_id}",
            "scene_id": f"eq.{scene_id}",
            "limit": "1",
        },
    )
    if not isinstance(scenes, list) or not scenes:
        return None
    q_rows = _rest_get_all(
        "synthetic_questions",
        query={
            "select": "*",
            "dataset_family": f"eq.{dataset_family}",
            "batch_id": f"eq.{batch_id}",
            "scene_id": f"eq.{scene_id}",
            "order": "question_id.asc",
        },
    )
    h_rows = _rest_get_all(
        "synthetic_review_history",
        query={
            "select": "*",
            "dataset_family": f"eq.{dataset_family}",
            "batch_id": f"eq.{batch_id}",
            "scene_id": f"eq.{scene_id}",
            "order": "reviewed_at.asc,id.asc",
        },
    )
    return _assemble_scene_metadata(
        scenes[0],
        q_rows,
        h_rows,
    )


def sb_list_synthetic_scenes(dataset_family: str) -> list[dict]:
    scenes = _rest_get_all(
        "synthetic_scenes",
        query={
            "select": "*",
            "dataset_family": f"eq.{dataset_family}",
            "order": "batch_id.asc,scene_id.asc",
        },
    )
    if not scenes:
        return []
    q_rows = _rest_get_all(
        "synthetic_questions",
        query={
            "select": "*",
            "dataset_family": f"eq.{dataset_family}",
            "order": "batch_id.asc,scene_id.asc,question_id.asc",
        },
    )
    h_rows = _rest_get_all(
        "synthetic_review_history",
        query={
            "select": "*",
            "dataset_family": f"eq.{dataset_family}",
            "order": "reviewed_at.asc,id.asc",
        },
    )
    q_by_scene: dict[tuple[str, str], list[dict]] = {}
    for q in q_rows:
        q_by_scene.setdefault((q["batch_id"], q["scene_id"]), []).append(q)
    h_by_scene: dict[tuple[str, str], list[dict]] = {}
    for h in h_rows:
        h_by_scene.setdefault((h["batch_id"], h["scene_id"]), []).append(h)

    return [
        _assemble_scene_metadata(
            s,
            q_by_scene.get((s["batch_id"], s["scene_id"]), []),
            h_by_scene.get((s["batch_id"], s["scene_id"]), []),
        )
        for s in scenes
    ]


def sb_save_synthetic_scene_metadata(
    dataset_family: str,
    metadata_dict: dict,
) -> None:
    """Update question states and append new review_history rows (append-only)."""
    batch_id = metadata_dict["batch_id"]
    scene_id = metadata_dict["scene_id"]
    existing_history = _rest_get_all(
        "synthetic_review_history",
        query={
            "select": "question_id",
            "dataset_family": f"eq.{dataset_family}",
            "batch_id": f"eq.{batch_id}",
            "scene_id": f"eq.{scene_id}",
            "order": "id.asc",
        },
    )
    existing_counts: dict[str, int] = {}
    for row in existing_history:
        qid = row["question_id"]
        existing_counts[qid] = existing_counts.get(qid, 0) + 1

    new_history_rows: list[dict] = []
    for q in metadata_dict.get("questions", []):
        qid = q["question_id"]
        _rest_request(
            "PATCH",
            "synthetic_questions",
            query={
                "dataset_family": f"eq.{dataset_family}",
                "batch_id": f"eq.{batch_id}",
                "scene_id": f"eq.{scene_id}",
                "question_id": f"eq.{qid}",
            },
            body={
                "reference_answer": q["reference_answer"],
                "review_status": q["review_status"],
                "rejection_reason": q.get("rejection_reason"),
            },
            prefer="return=minimal",
        )
        history_list = q.get("review_history", [])
        already_stored = existing_counts.get(qid, 0)
        for entry in history_list[already_stored:]:
            new_history_rows.append(
                {
                    "dataset_family": dataset_family,
                    "batch_id": batch_id,
                    "scene_id": scene_id,
                    "question_id": qid,
                    "reviewer_id": entry["reviewer_id"],
                    "reviewed_at": entry["reviewed_at"],
                    "decision": entry["decision"],
                    "notes": entry["notes"],
                    "evidence_checked": entry["evidence_checked"],
                    "rejection_reason": entry.get("rejection_reason"),
                    "previous_reference_answer": entry.get("previous_reference_answer"),
                    "updated_reference_answer": entry.get("updated_reference_answer"),
                }
            )
    if new_history_rows:
        _rest_request(
            "POST",
            "synthetic_review_history",
            body=new_history_rows,
            prefer="return=minimal",
        )


def sb_download_synthetic_image(
    dataset_family: str,
    batch_id: str,
    scene_id: str,
) -> bytes:
    return _storage_request(
        "GET",
        "synthetic-images",
        _synthetic_object_path(dataset_family, batch_id, scene_id),
    )


# ---------------------------------------------------------------------------
# Synthetic Evaluation Runs
# ---------------------------------------------------------------------------
def sb_read_synthetic_evaluation_runs() -> list[dict]:
    return _rest_get_all(
        "synthetic_evaluation_runs",
        query={"select": "*", "order": "created_at.desc"},
    )


def sb_insert_synthetic_evaluation_run(run_dict: dict) -> None:
    _rest_request(
        "POST",
        "synthetic_evaluation_runs",
        query={"on_conflict": "run_id"},
        body=[run_dict],
        prefer="resolution=merge-duplicates,return=minimal",
    )


# ---------------------------------------------------------------------------
# Benchmark Reports
# ---------------------------------------------------------------------------
def sb_read_benchmark_report(report_key: str) -> object | None:
    rows = _rest_request(
        "GET",
        "benchmark_reports",
        query={"select": "payload", "report_key": f"eq.{report_key}", "limit": "1"},
    )
    if isinstance(rows, list) and rows:
        return rows[0].get("payload")
    return None
