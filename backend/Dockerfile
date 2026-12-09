# Backend image: FastAPI + knowledge sync.
# Built by docker-compose.yml (build context = project folder).
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Packages first, so code changes don't re-install them on every build.
COPY requirements.txt .
RUN pip install -r requirements.txt
# GPU annealing (CuPy). Only used when the container gets a GPU (docker-compose.gpu.yml);
# without one the app runs annealing on the CPU.
COPY requirements-gpu.txt .
RUN pip install -r requirements-gpu.txt

COPY backend ./backend

# Same user id as the host user (1000), so files written to ./data stay owned by you.
RUN useradd --uid 1000 --create-home app && mkdir -p /app/data && chown app /app/data
USER app

EXPOSE 8000
CMD ["python3", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
