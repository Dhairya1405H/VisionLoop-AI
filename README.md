# VisionLoop AI

VisionLoop AI is a local-first multimodal image-understanding, human-in-the-loop reference review, and model evaluation workspace. It pairs deterministic synthetic visual inspection datasets and Gemini-assisted analysis with role-based reviewer workflows, local Ollama Qwen2.5-VL evaluation, and historical run comparison.

## Problem

Evaluating vision-language models (VLMs) on visual question answering requires trustworthy ground truth and clear provenance. When AI-generated answers, proposed references, and unverified labels are mixed together, evaluation scores become unreliable. VisionLoop AI separates generated model predictions, AI verification suggestions, and human-approved reference answers—ensuring that only explicitly reviewed and approved references are used for benchmark evaluation, while preserving full audit history and model attribution.

## Key Capabilities

- **Two Deterministic Synthetic Image Families:**
  1. **Industrial Safety & Equipment Inspection** (`industrial_safety` — `factory_floor` scenes covering workers, personal protective equipment, fire extinguishers, and workplace hazards).
  2. **Road Traffic & Driving Safety** (`road_traffic_safety` — `urban_intersection` scenes covering vehicles, pedestrians, traffic signals, road signs, lane markings, and road hazards).
- **Human-in-the-Loop Reference Review & Editing:** Seeded Pillow scene generation with independent metadata, evidence visibility tracking, AI-assisted reference verification, append-only approval/rejection audit history, and Admin reference-answer editing.
- **Authentication & Role-Based Access Control (RBAC):** First-run Admin setup without hardcoded credentials, `scrypt` password hashing, 24-hour bearer session tokens, and `admin` / `reviewer` role enforcement on backend routes.
- **Qwen2.5-VL Evaluation & Remote LoRA Adapter Support:** Local **Base Qwen** (`qwen2.5vl:7b`) evaluation via Ollama with structured JSON extraction, bounded retry on malformed responses, exact/normalized matching, optional semantic judging, and an isolated **Remote LoRA** adapter contract (`remote_lora_service/`).
- **Saved Runs, Run-to-Run Comparison & Exports:** Persistent evaluation run history, category accuracy breakdowns, error analysis, historical Run A vs. Run B comparison, and client-side JSON and CSV exports.
- **Uploaded Image Dataset Workflow:** Support for uploading JPG, JPEG, PNG, or WEBP images (up to 10 MiB), generating categorized Q&A pairs with Gemini, reviewing proposed references, and running per-image evaluations.

## Synthetic Image Families & Review Workflow

### 1. Synthetic Image Families

VisionLoop AI registers two domain-specific synthetic families via `GET /synthetic-datasets/image-families`:

| Family ID | Name | Scene Type | Focus Areas |
|---|---|---|---|
| `industrial_safety` | Industrial Safety & Equipment Inspection | `factory_floor` | Workers, helmets/vests (PPE), fire extinguishers, oil spills, exposed cables, blocked aisles |
| `road_traffic_safety` | Road Traffic & Driving Safety | `urban_intersection` | Vehicles, pedestrians, traffic signals, road signs, lane markings, road hazards |

Each family stores its generated PNGs and JSON metadata in an isolated directory (`backend/data/synthetic_industrial_safety/` and `backend/data/synthetic_road_traffic_safety/`). Repeating a generation request with the same `seed` and `count` (or explicit `scene_specs`) reproduces identical PNGs and metadata.

### 2. Human Review & Reference-Answer Editing

1. **Generate:** `POST /synthetic-datasets/{family}/generate` creates seeded scenes with deterministic questions, exact reference answers, and `evidence_objects` provenance. All new references start in **`pending`** status.
2. **AI-Assisted Verification (Optional):** Reviewers or Admins can trigger `POST /synthetic-datasets/{family}/{batch_id}/{scene_id}/questions/{question_id}/ai-verify`. Gemini inspects the scene image, question, and candidate reference to return an advisory verification check. **AI verification never auto-approves a reference.**
3. **Human Review:** Reviewers and Admins submit `approved` or `rejected` decisions with meaningful notes (and explicit evidence-check acknowledgement for approvals). Every decision is appended to the question's immutable review audit trail.
4. **Reference Editing (Admin Only):** If a `pending` or `rejected` reference answer needs correction, an Admin can edit it via `PUT /synthetic-datasets/{family}/{batch_id}/{scene_id}/questions/{question_id}/reference`, preserving the edit history and returning/keeping the question in reviewable state before approval.
5. **Approved Feed:** Evaluation runs read exclusively from `approved-references` for the selected dataset family; pending and rejected references are excluded.

## Authentication & Role-Based Access Control

All sensitive backend endpoints enforce bearer-token authentication and role checks in `backend/auth.py` and `backend/main.py`:

- **First-Run Admin Setup:** When no users exist yet (`GET /auth/status` returns `setup_required: true`), the UI prompts for creating the initial `admin` account via `POST /auth/setup-admin`. There are no hardcoded default passwords.
- **Password & Session Security:** Passwords are salted and hashed with `hashlib.scrypt` (`N=16384, r=8, p=1, dklen=32`). Login (`POST /auth/login`) issues a random bearer token whose SHA-256 hash is stored in `backend/data/sessions.json` with a 24-hour TTL. Sessions are restored via `GET /auth/me` and revoked via `POST /auth/logout`.
- **Roles:**
  - **`admin`:** Manage users (`GET/POST /auth/users`, `PUT /auth/users/{username}`), edit pending/rejected synthetic reference answers, approve/reject references, run AI verification, generate datasets, and run model evaluations.
  - **`reviewer`:** Inspect scenes and evidence, run AI verification, submit human reviews, and run model evaluations. Cannot manage users or edit reference answers.

## Qwen2.5-VL Evaluation & Remote LoRA Architecture

### Local Base Qwen (`qwen2.5vl:7b`)

- Executed by `OllamaMultimodalAdapter` in `backend/synthetic_evaluation.py` against Ollama's `/api/chat` endpoint (`format: "json"`).
- **Resilient Parsing & Bounded Retries:** `parse_ollama_batch_answers` handles raw JSON, markdown code fences, and surrounding prose, validates extracted `question_id` values against the expected scene questions, rejects duplicate or missing IDs, and performs a bounded retry (`max_parse_retries`) on malformed outputs. Malformed or missing answers are recorded as `ERROR` and are never silently marked correct.
- **Scoring:** Exact normalized matches score `100` (`CORRECT`). Optional semantic judging (`include_semantic_scoring`, configurable via `VISIONLOOP_SEMANTIC_EVALUATOR_MODEL`, defaulting to `qwen2.5vl:7b`) supplements non-exact answers without overriding ground-truth provenance.

### Remote LoRA Adapter & Deployment Requirements

- Executed by `RemoteLoRAMultimodalAdapter` when `VISIONLOOP_LORA_ENDPOINT` is configured.
- The deployable inference service lives in `remote_lora_service/` (`app.py`, `requirements.txt`, `README.md`) with root `Dockerfile` and `.dockerignore`, built for a GPU runtime (24 GiB+ VRAM recommended for Qwen2.5-VL-7B + PEFT adapter, e.g., Hugging Face Docker Space).
- **Current Limitation:** Remote LoRA GPU deployment is **not yet configured** in the checked local environment (`VISIONLOOP_LORA_ENDPOINT` is unset and `visionloop-qwen-lora` is not installed locally). As a result, `lora_qwen` accurately reports as `unavailable` rather than copying Base Qwen outputs or fabricating LoRA metrics.

## Saved Runs, Comparisons, Error Analysis & Exports

- **Saved Evaluation Runs:** `POST /synthetic-evaluations/runs` persists complete evaluation runs (dataset family, model summaries, per-question comparisons, category accuracy breakdowns, and error analysis items) to `backend/data/synthetic_evaluation_runs.json`.
- **Run-to-Run Comparison:** The **Model Evaluation** workspace supports comparing any two saved runs (**Run A vs. Run B**) within the evaluation history, with delta metrics and filtering (`ALL`, `CHANGED`, `IMPROVED`, `REGRESSED`, `UNCHANGED`).
- **JSON & CSV Exports:** Both individual evaluation runs and Run A vs. Run B comparisons can be exported directly from the UI as **JSON** or **CSV** files.

## Architecture

```text
React 19 + TypeScript + Vite (127.0.0.1:5173)
              │ REST / Bearer Auth / Multipart
              ▼
FastAPI + Uvicorn (127.0.0.1:8001)
   ├── Auth & RBAC: backend/auth.py (users.json, sessions.json)
   ├── Synthetic Datasets: industrial_safety & road_traffic_safety (Pillow PNG + JSON)
   ├── Gemini API: image analysis, proposed references, AI-assisted verification
   ├── Ollama (127.0.0.1:11434): local Base Qwen (qwen2.5vl:7b) evaluation & semantic judge
   ├── Remote LoRA Service (optional): remote_lora_service/ (GPU Docker service, not yet deployed)
   └── Local JSON Storage:
       ├── backend/data/users.json & sessions.json
       ├── backend/data/synthetic_industrial_safety/
       ├── backend/data/synthetic_road_traffic_safety/
       ├── backend/data/synthetic_evaluation_runs.json
       └── backend/ground_truth_dataset.json, evaluation_results.json, uploads/
```

## Windows Setup & Startup

### 1. Configure Environment Variables

Create `.env` in the repository root with your Gemini API key:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
```

Optional overrides:
- `VISIONLOOP_OLLAMA_URL` (default: `http://127.0.0.1:11434`)
- `VISIONLOOP_BASE_QWEN_MODEL` (default: `qwen2.5vl:7b`)
- `VISIONLOOP_SEMANTIC_EVALUATOR_MODEL` (default: `qwen2.5vl:7b`)
- `VISIONLOOP_LORA_ENDPOINT`, `VISIONLOOP_LORA_HEALTH_URL`, `VISIONLOOP_LORA_MODEL_NAME`, `VISIONLOOP_LORA_API_KEY` (only when a Remote LoRA GPU service is deployed)
- `VITE_API_BASE_URL` (frontend override for backend URL; default: `http://127.0.0.1:8001`)

Keep `.env` and `backend/data/users.json` / `sessions.json` out of version control.

### 2. Prepare the Backend Environment (PowerShell)

If the project `venv` is not already prepared:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
```

See `.env.example` for all supported environment variables.

### 3. Prepare the Frontend (PowerShell)

```powershell
Set-Location .\frontend
npm.cmd ci
```

*(Note: Using `npm.cmd` / `npx.cmd` avoids Windows PowerShell `.ps1` execution-policy blocks if script execution is restricted.)*

### 4. Optional Supabase Persistence & Private Storage

By default, when `SUPABASE_URL` and `SUPABASE_SECRET_KEY` are unset, the backend automatically falls back to local JSON and image storage under `backend/`.

To persist users, sessions, uploaded datasets, synthetic scenes, append-only review history, evaluation runs, and images in Supabase:

1. Run `backend/migrations/001_initial_schema.sql` in your Supabase SQL Editor. This enables Row Level Security (RLS) on all nine tables (with no permissive browser/anonymous policies), enforces append-only triggers on `synthetic_review_history`, and creates two **private** Storage buckets (`synthetic-images` and `uploaded-images`).
2. Configure backend-only environment variables in `.env` (local) or your cloud host's secret settings (e.g., Render):
   - `SUPABASE_URL=https://your-project.supabase.co`
   - `SUPABASE_SECRET_KEY=your-secret-key`
3. Never expose `SUPABASE_SECRET_KEY` in `frontend/` code or `VITE_*` variables. All database queries and private Storage image streams are proxied through authenticated FastAPI routes.

### 5. Optional Local Ollama Model

To run local Base Qwen evaluation, ensure Ollama is running and `qwen2.5vl:7b` is pulled:

```powershell
ollama pull qwen2.5vl:7b
```

### 6. Start the Application

Open two PowerShell terminals:

**Terminal 1 — Backend (from repository root):**

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
```

**Terminal 2 — Frontend (from `frontend/`):**

```powershell
Set-Location .\frontend
npm.cmd run dev
```

- Frontend UI: `http://127.0.0.1:5173`
- Backend API & Swagger docs: `http://127.0.0.1:8001/docs`

## API Endpoints

All routes are implemented in `backend/main.py`:

### Authentication & User Management
| Method | Route | Purpose |
|---|---|---|
| `GET` | `/auth/status` | Check whether first-run admin setup is required and current auth state |
| `POST` | `/auth/setup-admin` | Create initial Admin user (first-run only) |
| `POST` | `/auth/login` | Authenticate username/password and issue bearer token |
| `POST` | `/auth/logout` | Revoke current bearer session |
| `GET` | `/auth/me` | Restore current authenticated user profile |
| `GET` | `/auth/users` | List all users (Admin only) |
| `POST` | `/auth/users` | Create a new Admin or Reviewer user (Admin only) |
| `PUT` | `/auth/users/{username}` | Update user display name, role, active state, or password (Admin only) |

### Synthetic Datasets & Human Review
| Method | Route | Purpose |
|---|---|---|
| `GET` | `/synthetic-datasets/image-families` | List registered synthetic image families |
| `POST` | `/synthetic-datasets/industrial-safety/generate` | Generate deterministic Industrial Safety scenes |
| `GET` | `/synthetic-datasets/industrial-safety/scenes` | List Industrial Safety scenes and review counts |
| `GET` | `/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}` | Read Industrial Safety scene metadata and questions |
| `GET` | `/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}/image` | Serve Industrial Safety PNG image |
| `POST` | `/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}/questions/{question_id}/ai-verify` | Run Gemini AI-assisted verification check |
| `PUT` | `/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}/questions/{question_id}/reference` | Edit pending/rejected reference answer (Admin only) |
| `POST` | `/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}/questions/{question_id}/review` | Submit human approval or rejection |
| `GET` | `/synthetic-datasets/industrial-safety/approved-references` | List approved Industrial Safety references |
| `GET` | `/synthetic-datasets/industrial-safety/reviews` | List Industrial Safety review audit history |
| `POST` | `/synthetic-datasets/road-traffic-safety/generate` | Generate deterministic Road Traffic Safety scenes |
| `GET` | `/synthetic-datasets/road-traffic-safety/scenes` | List Road Traffic Safety scenes and review counts |
| `GET` | `/synthetic-datasets/road-traffic-safety/{batch_id}/{scene_id}` | Read Road Traffic Safety scene metadata and questions |
| `GET` | `/synthetic-datasets/road-traffic-safety/{batch_id}/{scene_id}/image` | Serve Road Traffic Safety PNG image |
| `POST` | `/synthetic-datasets/road-traffic-safety/{batch_id}/{scene_id}/questions/{question_id}/ai-verify` | Run Gemini AI-assisted verification check |
| `PUT` | `/synthetic-datasets/road-traffic-safety/{batch_id}/{scene_id}/questions/{question_id}/reference` | Edit pending/rejected reference answer (Admin only) |
| `POST` | `/synthetic-datasets/road-traffic-safety/{batch_id}/{scene_id}/questions/{question_id}/review` | Submit human approval or rejection |
| `GET` | `/synthetic-datasets/road-traffic-safety/approved-references` | List approved Road Traffic Safety references |
| `GET` | `/synthetic-datasets/road-traffic-safety/reviews` | List Road Traffic Safety review audit history |

### Synthetic Model Evaluation
| Method | Route | Purpose |
|---|---|---|
| `GET` | `/synthetic-evaluations/models` | Check availability of Base Qwen and Remote LoRA adapters |
| `GET` | `/synthetic-evaluations/runs` | List saved synthetic evaluation runs |
| `GET` | `/synthetic-evaluations/runs/{run_id}` | Read full details for a saved evaluation run |
| `POST` | `/synthetic-evaluations/runs` | Execute and persist a new evaluation run over approved references |

### Uploaded Dataset, Legacy Evaluation & Benchmark Report
| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Backend health check |
| `POST` | `/ask` | Generate a text response with Gemini |
| `POST` | `/analyze-image` | Answer a question about an uploaded image |
| `POST` | `/auto-analyze` | Generate description, 5 categorized Q&As, and proposed references |
| `POST` | `/dataset` | Save uploaded image and analysis |
| `GET` | `/dataset` | List saved dataset records |
| `GET` | `/dataset/{image_id}` | Read one dataset record |
| `GET` | `/dataset/{image_id}/image` | Serve saved dataset image |
| `PUT` | `/dataset/{image_id}/reference-answers` | Update reference answers (resets verification) |
| `POST` | `/dataset/{image_id}/verify` | Verify non-empty reference answers |
| `POST` | `/dataset/{image_id}/approve-proposed-references` | Copy selected proposals to references and verify |
| `POST` | `/evaluate/{image_id}` | Evaluate saved AI answers against verified references |
| `POST` | `/evaluate-model-answers/{image_id}` | Evaluate submitted model answers against verified references |
| `POST` | `/evaluate-provisional/{image_id}` | Run provisional local-model evaluation against proposed references |
| `GET` | `/evaluations/{image_id}` | List saved per-image evaluations newest first |
| `GET` | `/models/status` | Check local Ollama and Remote LoRA status |
| `GET` | `/benchmark/report` | Read saved benchmark report JSON |
| `GET` | `/benchmark/comparison` | Read saved Base vs. LoRA comparison report |
| `POST` | `/benchmark/comparison/semantic-evaluation` | Run semantic scoring on saved benchmark comparison |

## Automated Testing & Build Verification

Run the automated test suites and frontend build from PowerShell:

```powershell
# Backend unit tests (from repository root)
.\venv\Scripts\python.exe -m unittest discover -s backend -p "test_*.py" -v

# Remote LoRA service unit tests (from repository root)
.\venv\Scripts\python.exe -m unittest discover -s remote_lora_service -p "test_*.py" -v

# Frontend TypeScript check & production build (from frontend/)
Set-Location .\frontend
.\node_modules\.bin\tsc.cmd --noEmit
npm.cmd run build
```

**Latest verified results (December 6, 2026):**
- **Backend unit tests:** **62 passed** (`Ran 62 tests in 6.675s`, `OK`)
- **Remote LoRA service tests:** **13 passed** (`Ran 13 tests in 0.413s`, `OK`)
- **Frontend TypeScript check (`tsc --noEmit`):** **Passed** (`exit code 0`)
- **Frontend production build (`tsc -b && vite build`):** **Passed** (`1583 modules transformed`, built in `4.43s`)

## Known Limitations

- **Remote LoRA GPU Deployment:** The `remote_lora_service/` Docker service and `RemoteLoRAMultimodalAdapter` are implemented and unit-tested, but a remote GPU endpoint is **not yet deployed or configured** in the checked environment.
- **JSON File Persistence:** Users, sessions, synthetic batches, and evaluation runs are stored as local JSON files rather than a relational database.
- **Screenshots:** Real application screenshots are not currently included in the repository; any screenshots added under `docs/screenshots/` must be genuine captures of the running UI rather than fabricated placeholders.
