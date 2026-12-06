FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/data/huggingface \
    TOKENIZERS_PARALLELISM=false \
    VISIONLOOP_LORA_ADAPTER_ARCHIVE=/app/VisionLoop-LoRA-Adapter-Trained.zip \
    VISIONLOOP_LORA_ADAPTER_CACHE=/tmp/visionloop-lora-adapters \
    VISIONLOOP_LORA_MODEL_NAME=visionloop-qwen-lora

WORKDIR /app

COPY remote_lora_service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY remote_lora_service/app.py /app/app.py
COPY remote_lora_service/README.md /app/README.md
COPY models/VisionLoop-LoRA-Adapter-Trained.zip.zip /app/VisionLoop-LoRA-Adapter-Trained.zip

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=40m --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=3)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
