from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.auth import read_sessions, read_users
from backend.main import (
    BACKEND_DIRECTORY,
    BENCHMARK_COMPARISON_REPORT_PATH,
    BENCHMARK_REPORT_PATH,
    DATASET_STORAGE_PATH,
    EVALUATION_STORAGE_PATH,
    ROAD_TRAFFIC_DATASET_DIRECTORY,
    SYNTHETIC_DATASET_DIRECTORY,
    SYNTHETIC_EVALUATION_RUNS_PATH,
    UPLOADS_DIRECTORY,
    DatasetRecord,
    EvaluationResult,
)
from backend.supabase_storage import (
    SupabaseStorageError,
    _rest_get_all,
    _rest_request,
    _storage_request,
    is_supabase_enabled,
    sb_insert_synthetic_evaluation_run,
    sb_save_synthetic_scene,
    sb_save_synthetic_scene_metadata,
    sb_upsert_dataset_evaluations,
    sb_upsert_dataset_records,
    sb_upsert_users,
)
from backend.synthetic_evaluation import SyntheticEvaluationRun
from backend.synthetic_industrial_safety import (
    GENERATOR_VERSION as INDUSTRIAL_GENERATOR_VERSION,
    SyntheticSceneMetadata,
    _upgrade_scene_metadata,
)
from backend.synthetic_road_traffic import (
    ROAD_TRAFFIC_GENERATOR_VERSION,
    RoadTrafficSceneMetadata,
)


_EXPLICIT_IMAGE_MIME_TYPES: dict[str, str] = {
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def _resolve_image_mime_type(path: Path) -> str:
    explicit = _EXPLICIT_IMAGE_MIME_TYPES.get(path.suffix.lower())
    if explicit is not None:
        return explicit
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


@dataclass
class LocalPathsConfig:
    users_path: Path = BACKEND_DIRECTORY / "data" / "users.json"
    sessions_path: Path = BACKEND_DIRECTORY / "data" / "sessions.json"
    dataset_path: Path = DATASET_STORAGE_PATH
    evaluations_path: Path = EVALUATION_STORAGE_PATH
    uploads_dir: Path = UPLOADS_DIRECTORY
    industrial_dir: Path = SYNTHETIC_DATASET_DIRECTORY
    road_traffic_dir: Path = ROAD_TRAFFIC_DATASET_DIRECTORY
    eval_runs_path: Path = SYNTHETIC_EVALUATION_RUNS_PATH
    benchmark_report_path: Path = BENCHMARK_REPORT_PATH
    benchmark_comparison_path: Path = BENCHMARK_COMPARISON_REPORT_PATH


@dataclass
class MigrationReport:
    dry_run: bool
    source_counts: dict[str, int] = field(default_factory=dict)
    destination_counts: dict[str, int] = field(default_factory=dict)
    images_verified: int = 0
    images_uploaded: int = 0
    images_skipped_existing: int = 0
    checksum_mismatches: list[dict[str, str]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.checksum_mismatches and not self.failures


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_local_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}")
    return data


def _collect_synthetic_scenes(
    directory: Path,
    dataset_family: str,
) -> list[tuple[dict[str, Any], Path]]:
    if not directory.exists():
        return []
    scenes: list[tuple[dict[str, Any], Path]] = []
    for batch_dir in sorted(directory.iterdir()):
        if not batch_dir.is_dir():
            continue
        for json_path in sorted(batch_dir.glob("scene-*.json")):
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            if dataset_family == "industrial_safety":
                meta = SyntheticSceneMetadata.model_validate(
                    _upgrade_scene_metadata(raw)
                ).model_dump(mode="json")
            else:
                meta = RoadTrafficSceneMetadata.model_validate(raw).model_dump(
                    mode="json"
                )
            png_path = json_path.with_suffix(".png")
            scenes.append((meta, png_path))
    return scenes


def collect_local_inventory(paths: LocalPathsConfig) -> dict[str, Any]:
    """Read all local JSON files and image paths without modifying any source."""
    users = (
        [
            u.model_dump(mode="json")
            for u in _read_users_local_only(paths.users_path)
        ]
    )
    sessions = (
        [
            s.model_dump(mode="json")
            for s in _read_sessions_local_only(paths.sessions_path)
        ]
    )
    dataset_records = [
        DatasetRecord.model_validate(item).model_dump(mode="json")
        for item in _read_local_json_list(paths.dataset_path)
    ]
    dataset_evaluations = [
        EvaluationResult.model_validate(item).model_dump(mode="json")
        for item in _read_local_json_list(paths.evaluations_path)
    ]
    industrial_scenes = _collect_synthetic_scenes(
        paths.industrial_dir, "industrial_safety"
    )
    road_traffic_scenes = _collect_synthetic_scenes(
        paths.road_traffic_dir, "road_traffic_safety"
    )
    eval_runs = [
        SyntheticEvaluationRun.model_validate(item).model_dump(mode="json")
        for item in _read_local_json_list(paths.eval_runs_path)
    ]

    benchmark_reports: dict[str, Any] = {}
    if paths.benchmark_report_path.exists():
        benchmark_reports["visionloop_benchmark_report"] = json.loads(
            paths.benchmark_report_path.read_text(encoding="utf-8")
        )
    if paths.benchmark_comparison_path.exists():
        benchmark_reports["visionloop_base_lora_comparison"] = json.loads(
            paths.benchmark_comparison_path.read_text(encoding="utf-8")
        )

    uploaded_images: list[tuple[str, Path, str]] = []
    for rec in dataset_records:
        filename = Path(str(rec["stored_image_path"])).name
        img_path = paths.uploads_dir / filename
        uploaded_images.append((filename, img_path, _resolve_image_mime_type(img_path)))

    return {
        "users": users,
        "sessions": sessions,
        "dataset_records": dataset_records,
        "dataset_evaluations": dataset_evaluations,
        "industrial_scenes": industrial_scenes,
        "road_traffic_scenes": road_traffic_scenes,
        "eval_runs": eval_runs,
        "benchmark_reports": benchmark_reports,
        "uploaded_images": uploaded_images,
    }


def _read_users_local_only(users_path: Path):
    if not users_path.exists():
        return []
    from backend.auth import StoredUser

    raw = json.loads(users_path.read_text(encoding="utf-8"))
    return [StoredUser.model_validate(item) for item in raw]


def _read_sessions_local_only(sessions_path: Path):
    if not sessions_path.exists():
        return []
    from backend.auth import StoredSession

    raw = json.loads(sessions_path.read_text(encoding="utf-8"))
    return [StoredSession.model_validate(item) for item in raw]


def _ensure_storage_object_idempotent(
    bucket: str,
    object_path: str,
    source_bytes: bytes,
    content_type: str,
    report: MigrationReport,
) -> bool:
    """Upload object only if absent; verify checksum if already present."""
    source_sha = _sha256_bytes(source_bytes)
    try:
        existing_bytes = _storage_request("GET", bucket, object_path)
        existing_sha = _sha256_bytes(existing_bytes)
        if existing_sha != source_sha:
            report.checksum_mismatches.append(
                {
                    "bucket": bucket,
                    "object_path": object_path,
                    "source_sha256": source_sha,
                    "destination_sha256": existing_sha,
                }
            )
            return False
        report.images_skipped_existing += 1
        report.images_verified += 1
        return True
    except FileNotFoundError:
        _storage_request(
            "POST",
            bucket,
            object_path,
            data=source_bytes,
            content_type=content_type,
            upsert=False,
        )
        verified_bytes = _storage_request("GET", bucket, object_path)
        verified_sha = _sha256_bytes(verified_bytes)
        if verified_sha != source_sha:
            report.checksum_mismatches.append(
                {
                    "bucket": bucket,
                    "object_path": object_path,
                    "source_sha256": source_sha,
                    "destination_sha256": verified_sha,
                }
            )
            return False
        report.images_uploaded += 1
        report.images_verified += 1
        return True


def run_migration(
    *,
    dry_run: bool = True,
    paths: LocalPathsConfig | None = None,
) -> MigrationReport:
    cfg = paths or LocalPathsConfig()
    inv = collect_local_inventory(cfg)
    report = MigrationReport(dry_run=dry_run)

    ind_questions = sum(len(m.get("questions", [])) for m, _ in inv["industrial_scenes"])
    rt_questions = sum(len(m.get("questions", [])) for m, _ in inv["road_traffic_scenes"])
    ind_history = sum(
        len(q.get("review_history", []))
        for m, _ in inv["industrial_scenes"]
        for q in m.get("questions", [])
    )
    rt_history = sum(
        len(q.get("review_history", []))
        for m, _ in inv["road_traffic_scenes"]
        for q in m.get("questions", [])
    )

    report.source_counts = {
        "users": len(inv["users"]),
        "sessions": len(inv["sessions"]),
        "dataset_records": len(inv["dataset_records"]),
        "dataset_evaluations": len(inv["dataset_evaluations"]),
        "uploaded_images": len(inv["uploaded_images"]),
        "synthetic_scenes": len(inv["industrial_scenes"]) + len(inv["road_traffic_scenes"]),
        "synthetic_questions": ind_questions + rt_questions,
        "synthetic_review_history": ind_history + rt_history,
        "synthetic_evaluation_runs": len(inv["eval_runs"]),
        "benchmark_reports": len(inv["benchmark_reports"]),
    }

    # Validate local image readability & SHA-256 even during dry-run
    for filename, img_path, _mime in inv["uploaded_images"]:
        if not img_path.is_file():
            report.failures.append(f"Missing uploaded image file: {filename}")
        else:
            _sha256_bytes(img_path.read_bytes())

    for family, items in (
        ("industrial_safety", inv["industrial_scenes"]),
        ("road_traffic_safety", inv["road_traffic_scenes"]),
    ):
        for meta, png_path in items:
            if not png_path.is_file():
                report.failures.append(
                    f"Missing synthetic image ({family}/{meta['batch_id']}/{meta['scene_id']})"
                )
            else:
                actual_sha = _sha256_bytes(png_path.read_bytes())
                if actual_sha != meta["image_sha256"]:
                    report.checksum_mismatches.append(
                        {
                            "bucket": "synthetic-images",
                            "object_path": f"{family}/{meta['batch_id']}/{meta['scene_id']}.png",
                            "source_sha256": meta["image_sha256"],
                            "destination_sha256": actual_sha,
                        }
                    )

    if dry_run:
        return report

    if not is_supabase_enabled():
        raise SupabaseStorageError(
            "SUPABASE_URL and SUPABASE_SECRET_KEY must be set to run --execute."
        )

    # 1. Users & Sessions
    sb_upsert_users(inv["users"])
    if inv["sessions"]:
        _rest_request(
            "POST",
            "sessions",
            query={"on_conflict": "token_hash"},
            body=inv["sessions"],
            prefer="resolution=merge-duplicates,return=minimal",
        )

    # 2. Uploaded images + Dataset records + Legacy evaluations
    for filename, img_path, mime in inv["uploaded_images"]:
        if img_path.is_file():
            _ensure_storage_object_idempotent(
                "uploaded-images", filename, img_path.read_bytes(), mime, report
            )
    sb_upsert_dataset_records(inv["dataset_records"])
    sb_upsert_dataset_evaluations(inv["dataset_evaluations"])

    # 3. Synthetic scenes, questions, PNGs, and append-only review history
    for family, gen_ver, items in (
        ("industrial_safety", INDUSTRIAL_GENERATOR_VERSION, inv["industrial_scenes"]),
        ("road_traffic_safety", ROAD_TRAFFIC_GENERATOR_VERSION, inv["road_traffic_scenes"]),
    ):
        for meta, png_path in items:
            if not png_path.is_file():
                continue
            png_bytes = png_path.read_bytes()
            obj_path = f"{family}/{meta['batch_id']}/{meta['scene_id']}.png"
            ok = _ensure_storage_object_idempotent(
                "synthetic-images", obj_path, png_bytes, "image/png", report
            )
            if not ok:
                continue
            sb_save_synthetic_scene(family, meta, png_bytes, gen_ver, upload_image=False)
            if any(q.get("review_history") for q in meta.get("questions", [])):
                sb_save_synthetic_scene_metadata(family, meta)

    # 4. Synthetic evaluation runs
    for run in inv["eval_runs"]:
        sb_insert_synthetic_evaluation_run(run)

    # 5. Benchmark reports
    for report_key, payload in inv["benchmark_reports"].items():
        _rest_request(
            "POST",
            "benchmark_reports",
            query={"on_conflict": "report_key"},
            body=[{"report_key": report_key, "payload": payload}],
            prefer="resolution=merge-duplicates,return=minimal",
        )

    # 6. Destination count verification
    report.destination_counts = {
        "users": len(_rest_get_all("users", query={"select": "user_id"})),
        "sessions": len(_rest_get_all("sessions", query={"select": "token_hash"})),
        "dataset_records": len(_rest_get_all("dataset_records", query={"select": "image_id"})),
        "dataset_evaluations": len(_rest_get_all("dataset_evaluations", query={"select": "evaluation_id"})),
        "synthetic_scenes": len(_rest_get_all("synthetic_scenes", query={"select": "scene_id"})),
        "synthetic_questions": len(_rest_get_all("synthetic_questions", query={"select": "question_id"})),
        "synthetic_review_history": len(_rest_get_all("synthetic_review_history", query={"select": "id"})),
        "synthetic_evaluation_runs": len(_rest_get_all("synthetic_evaluation_runs", query={"select": "run_id"})),
        "benchmark_reports": len(_rest_get_all("benchmark_reports", query={"select": "report_key"})),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Idempotent local-to-Supabase data migration for VisionLoop AI "
            "(dry-run by default; live writes require both --execute and --confirm)."
        )
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Request live migration writes to Supabase (must be paired with --confirm).",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Explicitly confirm live Supabase writes when paired with --execute.",
    )
    args = parser.parse_args(argv)
    if args.execute and not args.confirm:
        print(
            "Refusing live migration: --execute requires --confirm. "
            "Re-run with both --execute and --confirm, or omit --execute for dry-run.",
            file=sys.stderr,
        )
        return 2

    dry_run = not (args.execute and args.confirm)
    report = run_migration(dry_run=dry_run)
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
