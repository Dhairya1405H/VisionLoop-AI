# VisionLoop AI

VisionLoop AI is a local-first image-understanding and evaluation workspace. It combines Gemini-powered image analysis with a reviewable image dataset, saved evaluation history, and local Ollama model checks.

## Problem

Image-question answering needs more than a plausible answer: teams need to inspect questions, maintain trustworthy references, and compare model responses without confusing AI suggestions with ground truth. VisionLoop separates generated answers, proposed references, and approved references so evaluation results retain their provenance.

## Features

- Upload JPG, JPEG, PNG, or WEBP images up to 10 MiB.
- Generate an image description and one question for each of five visual categories.
- Cover object identification, object counting, colors and attributes, spatial relationships, and scene understanding.
- Generate model answers and, in a separate Gemini request, proposed reference answers.
- Save images and analysis locally; browse records, search and filter the dataset, and preview saved images.
- Edit references and explicitly verify entered or proposed answers.
- Run provisional evaluations with available local Ollama models and view per-image evaluation history.
- View the saved benchmark report, dashboard activity, and model availability.

## Workflow

1. Select an image in **Image Dataset**. The client and backend validate its format and size.
2. `POST /auto-analyze` asks Gemini for a description and five questions, generates an answer for each question, and makes a separate request for proposed references.
3. The frontend saves the image and analysis through `POST /dataset`. The saved record keeps `ai_answer`, `proposed_reference_answer`, `reference_answer`, and `verification_status` distinct; a proposal does not populate or verify the approved reference automatically.
4. The app requests provisional evaluation using proposed references and whichever configured Ollama models are available. These results are marked provisional.
5. A user may review proposals, approve selected proposals or enter references, and explicitly verify them.
6. Once all references are verified, `POST /evaluate/{image_id}` evaluates the saved AI answers against those references. Evaluation history is persisted and displayed newest first.

## Architecture

```text
React + TypeScript + Vite (127.0.0.1:5173)
              │ REST / multipart requests
              ▼
FastAPI (127.0.0.1:8001)
   ├── Gemini API: image analysis, proposed references, semantic scoring
   ├── Ollama (127.0.0.1:11434): optional local Qwen inference
   └── Local files:
       ├── backend/ground_truth_dataset.json
       ├── backend/evaluation_results.json
       ├── backend/uploads/
       └── backend/data/visionloop_benchmark_report.json
```

The backend uses JSON files rather than a database. Keep the dataset JSON, evaluation JSON, and upload files together; deleting or moving them can break saved records or history.

## Technology

- **Frontend:** React 19, TypeScript, Vite 6, Lucide React.
- **Backend:** Python 3, FastAPI, Pydantic, Uvicorn, Pillow, `python-dotenv`, and the Google GenAI SDK.
- **Inference:** Gemini model ID `gemini-3.5-flash-lite` is configured in the backend. Local provisional Qwen inference uses Ollama.
- **Persistence:** JSON files and image files under `backend/`.

The checked workspace uses Python 3.11.8, Node.js 26.13.1, and npm 11.20.0. It has no `requirements.txt` or Python lockfile, so fresh Python environments do not have pinned dependency versions. The existing project `venv` is the tested environment.

## Windows setup

### 1. Configure Gemini

The backend requires `GEMINI_API_KEY` at startup. If your local root `.env` is not already configured, create or edit it in the repository root and provide your own key:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
```

Keep `.env` private and out of version control. Do not put a real key in source code, screenshots, issue reports, or terminal transcripts.

### 2. Prepare the backend environment

From PowerShell at the repository root, create a virtual environment if needed (skip this if the existing `venv` is already prepared) and install the backend runtime dependencies:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install fastapi uvicorn google-genai pillow pydantic python-dotenv python-multipart
```

The repository does not currently provide a dependency manifest; the package list above reflects the direct runtime imports and FastAPI multipart support. For repeatable setup, use the provided project `venv` when available.

### 3. Prepare the frontend

Install the locked frontend dependencies:

```powershell
Set-Location .\frontend
npm ci
```

### 4. Optional local Qwen runtime

Provisional Qwen evaluation requires a running Ollama service and the named model to be installed. The current Base Qwen model name is `qwen2.5vl:7b`. The backend currently checks for `visionloop-qwen-lora` as the LoRA model name; it is not installed in the checked local runtime. Model downloads and hardware requirements are managed separately from this application.

## Start the application

Open two PowerShell terminals. Run the backend command from the repository root:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
```

Run the frontend from the `frontend` directory:

```powershell
Set-Location .\frontend
npm run dev
```

Vite is configured to bind to `127.0.0.1:5173` and to fail if that port is already in use. The frontend defaults to the backend at `http://127.0.0.1:8001`; `VITE_API_BASE_URL` can override that API URL. The backend's default Ollama URL is `http://127.0.0.1:11434`; `VISIONLOOP_OLLAMA_URL` can override it.

FastAPI's interactive API documentation is available at [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs).

## API overview

All routes below are implemented by `backend/main.py`. Request and response schemas are available in `/docs`.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Backend health message. |
| `POST` | `/ask` | Generate a text answer with Gemini. |
| `POST` | `/analyze-image` | Answer a supplied question about an uploaded image. |
| `POST` | `/auto-analyze` | Generate the description, five categorized questions and answers, and independent proposed references. |
| `POST` | `/dataset` | Save an image and its analysis; idempotent retries can return the existing record. |
| `GET` | `/dataset` | List saved dataset records. |
| `GET` | `/dataset/{image_id}` | Get one saved dataset record. |
| `GET` | `/dataset/{image_id}/image` | Serve the saved image. |
| `PUT` | `/dataset/{image_id}/reference-answers` | Update reference answers; edited answers return to pending verification. |
| `POST` | `/dataset/{image_id}/verify` | Verify non-empty reference answers. |
| `POST` | `/dataset/{image_id}/approve-proposed-references` | Explicitly copy selected proposals to references and verify them. |
| `POST` | `/evaluate/{image_id}` | Evaluate stored AI answers against verified references and save the result. |
| `POST` | `/evaluate-model-answers/{image_id}` | Evaluate submitted model answers against verified references and save the result. |
| `POST` | `/evaluate-provisional/{image_id}` | Run provisional evaluations against AI-proposed references for requested local models. |
| `POST` | `/synthetic-datasets/industrial-safety/generate` | Generate seeded Pillow factory scenes with per-image JSON ground truth, questions, and exact reference answers. |
| `GET` | `/synthetic-datasets/industrial-safety/scenes` | List synthetic scenes with family context and pending/approved/rejected counts. |
| `GET` | `/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}` | Read generated scene metadata and its deterministic reference questions. |
| `GET` | `/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}/image` | Serve a generated industrial safety scene as PNG. |
| `POST` | `/synthetic-datasets/industrial-safety/{batch_id}/{scene_id}/questions/{question_id}/review` | Record an append-only human approval or rejection with reviewer, timestamp, notes, and evidence acknowledgement. |
| `GET` | `/synthetic-datasets/industrial-safety/approved-references` | Return only references whose latest review decision is approved. |
| `GET` | `/synthetic-datasets/industrial-safety/reviews` | View the complete synthetic-reference review history. |
| `GET` | `/models/status` | Check whether the configured Ollama model names are installed. |
| `GET` | `/evaluations/{image_id}` | Return saved evaluations newest first; responds with `404` when none exist. |
| `GET` | `/benchmark/report` | Read the saved benchmark report JSON. |

### Synthetic industrial safety dataset

`POST /synthetic-datasets/industrial-safety/generate` accepts `{"count": 5, "seed": 2026}` by default. Repeating the same request produces identical PNG and JSON files. To specify exact object counts, positions, equipment, and visibility, provide one `scene_specs` entry per scene; each entry has `workers`, `fire_extinguishers`, and `hazards` arrays, and empty arrays mean those objects are absent. Generated batches are saved under `backend/data/synthetic_industrial_safety/` and are kept separate from the existing reviewed dataset and evaluation history.

The formal image family is **Industrial Safety & Equipment Inspection**, with the application scenario “Workplace safety audits and equipment inspection.” Scene metadata includes the family, scene type, safety context, image hash, and generation seed. Every question carries evidence-object visibility and provenance. Phase 1 metadata is read compatibly as pending and is only rewritten when a review is submitted.

New references start **Pending**. A reviewer must provide an identifier and meaningful notes; approval additionally requires an explicit evidence-check acknowledgement. Rejection notes are retained as the rejection reason, and every later decision is appended to review history. The approved-references endpoint is the only synthetic reference feed intended for benchmark evaluation; it never includes pending or rejected answers. This review workflow is isolated from the existing dataset and evaluation history. Reviewer identifiers are user-submitted labels; the current local application does not authenticate reviewer identity.

## Model availability

In the checked local runtime, **Base Qwen** (`qwen2.5vl:7b`) is available through Ollama. **LoRA Qwen** (`visionloop-qwen-lora`) is paused because that Ollama model is not installed. The UI reports LoRA results as unavailable rather than copying Base Qwen outputs or claiming a LoRA improvement. The existing benchmark report remains a saved report and does not establish current LoRA runtime availability.

## Evaluation integrity

- `ai_answer` is a model-generated answer; it is not a reference.
- `proposed_reference_answer` is an independently generated AI suggestion and remains **unverified** until a user explicitly approves it.
- `reference_answer` is the approved reference used by verified evaluation. New or edited references are not verified automatically.
- Provisional model evaluations compare model answers with AI-proposed references. They are useful for early review, but are **not ground truth** and do not verify references.
- Verified evaluation requires non-empty, verified references for every question. Exact normalized matches receive a score of 100; other answers are scored by Gemini. A score of 80 or higher is labeled correct.
- Scores on one image or a small sample do not demonstrate generalization or model improvement.

## Benchmark methodology and limitations

`GET /benchmark/report` serves the saved `backend/data/visionloop_benchmark_report.json`; it does not rerun inference. The current report describes an 11-image Base Qwen vs. LoRA Qwen sample and includes average token F1, exact matches, first-token confidence, output-change counts, and top-token changes. The implementation does not recompute these aggregate report metrics on request, and the report itself does not document the underlying calculation details.

Treat the report as a small, precomputed comparison—not a statistically established result. Its historical LoRA numbers do not mean the LoRA model is currently installed or available. Current per-image provisional results are separately sourced from saved evaluations and explicitly labeled as AI-reference-based.

## Tests and build

From the repository root, run the backend's `unittest` suites using the project environment:

```powershell
.\venv\Scripts\python.exe -m unittest backend.test_benchmark_report backend.test_model_answer_evaluation backend.test_dataset_reference_workflow
```

The synthetic generator and human-review workflow tests are in `backend.test_synthetic_image_generation`.

Build the frontend from its directory:

```powershell
Set-Location .\frontend
npm run build
```

**Latest verified results (December 5, 2026):** backend suites passed, **20 tests**; frontend TypeScript check and Vite production build passed. The test run logged a transient Gemini `503` retry and the expected unavailable-LoRA path; neither caused a test failure.

## Screenshots

Screenshots are not currently available as image files in the repository. Replace these placeholders with real captures under `docs/screenshots/` when they are added:

- Dashboard: `docs/screenshots/dashboard.png` — _placeholder_
- Image Dataset and reference review: `docs/screenshots/dataset.png` — _placeholder_
- Benchmark Results and Model Comparison: `docs/screenshots/benchmark-models.png` — _placeholder_
- Evaluation History: `docs/screenshots/evaluation-history.png` — _placeholder_
