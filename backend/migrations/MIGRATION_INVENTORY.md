# VisionLoop AI — Phase 3A Local-to-Supabase Migration Inventory

**Workspace:** `D:\hackathon\VisionLoop-AI`  
**Target Supabase Project:** `https://ijwzboxhiaqoojxuktbw.supabase.co`  
**Migration Script:** `backend/migrate_to_supabase.py` (dry-run by default; requires both `--execute` and `--confirm` to write)

## Observed Local Persistence Inventory

| Source File / Directory | Target Supabase Table / Bucket | Observed Count |
|---|---|---|
| `backend/data/users.json` | `public.users` | 1 user |
| `backend/data/sessions.json` | `public.sessions` | 1 session |
| `backend/ground_truth_dataset.json` | `public.dataset_records` | 6 records |
| `backend/evaluation_results.json` | `public.dataset_evaluations` | 10 evaluations |
| `backend/uploads/*` | Bucket `uploaded-images` (private) | 6 image files |
| `backend/data/synthetic_industrial_safety/` | `public.synthetic_scenes`, `public.synthetic_questions`, `public.synthetic_review_history`, Bucket `synthetic-images` (private) | 13 scenes, 13 PNGs, 87 questions, 1 review history entry |
| `backend/data/synthetic_road_traffic_safety/` | `public.synthetic_scenes`, `public.synthetic_questions`, `public.synthetic_review_history`, Bucket `synthetic-images` (private) | 2 scenes, 2 PNGs, 14 questions, 1 review history entry |
| `backend/data/synthetic_evaluation_runs.json` | `public.synthetic_evaluation_runs` | 5 evaluation runs |
| `backend/data/visionloop_benchmark_report.json` | `public.benchmark_reports` (`visionloop_benchmark_report`) | 1 report object |
| `benchmark_reports/visionloop_base_lora_comparison.json` | `public.benchmark_reports` (`visionloop_base_lora_comparison`) | 1 report array (5 items) |

## Safety & Idempotency Guarantees

- **Dry-run by default:** Running `.\venv\Scripts\python.exe -m backend.migrate_to_supabase` validates all local JSON schemas and SHA-256 image checksums without connecting to Supabase.
- **Non-destructive:** Source JSON and image files are never deleted, renamed, or modified.
- **Checksum-guarded Storage uploads:** Existing objects in `uploaded-images` and `synthetic-images` are never overwritten; if an object already exists with a matching SHA-256 it is skipped and counted as verified, and if its SHA-256 differs a checksum mismatch is reported without overwriting.
- **Append-only audit history:** `synthetic_review_history` inserts only entries not already stored for `(dataset_family, batch_id, scene_id, question_id)`.
- **No credential exposure:** `SUPABASE_SECRET_KEY` is read strictly from environment variables and never printed in reports or logs.
