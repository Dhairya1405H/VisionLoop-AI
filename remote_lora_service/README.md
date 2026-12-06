---
title: VisionLoop Remote LoRA Inference
sdk: docker
app_port: 7860
---

# VisionLoop Remote LoRA Service

This Docker service provides the remote inference endpoint consumed by VisionLoop's backend. It loads the pinned Qwen2.5-VL base checkpoint and the trained PEFT adapter at container startup. It does not replace or call the local Ollama Base Qwen provider.

## Runtime contract

The service exposes:

- `GET /health` — returns `200` and `ready: true` only after the pinned processor, base model, and adapter load, and the inference API key is configured. Returns `503` while not ready.
- `POST /infer` — requires `Authorization: Bearer <service-key>` and accepts the backend's JSON contract:

```json
{
  "model": "visionloop-qwen-lora",
  "image_base64": "<base64-encoded JPG, PNG, or WEBP>",
  "questions": [
    { "category": "Object identification", "question": "..." },
    { "category": "Object counting", "question": "..." },
    { "category": "Colors and attributes", "question": "..." },
    { "category": "Spatial relationships", "question": "..." },
    { "category": "Scene understanding", "question": "..." }
  ]
}
```

Successful inference returns:

```json
{
  "answers": [
    { "category": "Object identification", "answer": "<answer>" },
    { "category": "Object counting", "answer": "<answer>" },
    { "category": "Colors and attributes", "answer": "<answer>" },
    { "category": "Spatial relationships", "answer": "<answer>" },
    { "category": "Scene understanding", "answer": "<answer>" }
  ]
}
```

The response contains one answer for each of the five requested categories. Inputs must use valid base64 image data and be at most 10 MiB after decoding. The service validates image format, dimensions, question categories, model name, and answer structure.

## Hugging Face Space deployment

1. Create a **Docker** Space and select a GPU runtime with sufficient VRAM (24 GiB or more is recommended for this 7B vision-language model).
2. Upload the root `Dockerfile` and `.dockerignore`, `remote_lora_service/app.py`, `remote_lora_service/requirements.txt`, `remote_lora_service/README.md`, and the adapter archive at `models/VisionLoop-LoRA-Adapter-Trained.zip.zip`. For the Space page description, use this service README as the Space-root `README.md` as well. The Dockerfile includes the nested service README in the image and copies the archive into the image under the canonical name `VisionLoop-LoRA-Adapter-Trained.zip`.
3. The adapter is currently ignored by the repository's general `models/` ignore rule. If intentionally adding it to a Space repo, add only this adapter archive (for example, `git add -f models/VisionLoop-LoRA-Adapter-Trained.zip.zip`). Do not add `.env`, dataset files, benchmark data, or evaluation history.
4. In the Space **Settings → Variables and secrets**, configure `VISIONLOOP_REMOTE_API_KEY` as a secret. Do not put its value in the Dockerfile, repository, logs, or command history. The service does not require a Hugging Face token for the public base model; if one is needed in a future private-model setup, configure it only as a Space secret.
5. Build and start the Space. Initial startup downloads the base model at revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` and safely extracts the adapter into a hash-named runtime cache. The Space remains not-ready until both model and adapter loading succeeds. Confirm `/health` reports ready before configuring VisionLoop.
6. Configure the VisionLoop backend environment with the Space URLs and the same secret value:

```text
VISIONLOOP_LORA_ENDPOINT=https://<space-host>.hf.space/infer
VISIONLOOP_LORA_HEALTH_URL=https://<space-host>.hf.space/health
VISIONLOOP_LORA_MODEL_NAME=visionloop-qwen-lora
VISIONLOOP_LORA_API_KEY=<set securely; do not commit>
```

Use the Space's actual `hf.space` hostname. Keep the key in backend secret storage, never in frontend variables.

## Local checks

Run the mock-backed service tests without downloading model weights:

```powershell
python -m unittest discover -s remote_lora_service -p "test_*.py" -v
```

To build the image from the project root (requires Docker and the adapter archive):

```powershell
docker build -t visionloop-remote-lora .
```

The container requires a CUDA-enabled GPU. A successful build or mock-backed test is not evidence that model loading or inference works; verify readiness and make a real authenticated inference request on the target GPU before declaring the provider operational.
