# rag-ocr: EasyOCR on the CPU (see app.py). Built by docker-compose.yml.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EASYOCR_MODULE_PATH=/models \
    OCR_MODEL_DIR=/models/model

WORKDIR /app

# CPU-only PyTorch: a fraction of the size of the GPU build, and the GPU stays free for Ollama.
RUN pip install --upgrade pip \
 && pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# The OCR models (text finder + English, and Japanese) are downloaded now, while
# building: the running container has no internet.
RUN python3 -c "import easyocr; [easyocr.Reader(langs, gpu=False, verbose=False, model_storage_directory='/models/model') for langs in (['en'], ['ja', 'en'])]" \
 && mkdir -p /models/user_network && chmod -R a+rX /models

COPY app.py ocr_engine.py ./

RUN useradd --uid 1000 --create-home app
USER app

EXPOSE 8000
CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
