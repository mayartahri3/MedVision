# CXR Assistant: FastAPI backend + React dashboard in one image (CPU).
# Build:  docker compose up --build        then open http://localhost:8000
# Models are NOT baked in: run scripts/fetch_serving_models.py first (it fills ./models).

# ---- 1. React build
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. Python runtime
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN grep -vE "^(torch|torchvision|dvc|pytest|faiss-cpu)" requirements.txt > req.txt && pip install -r req.txt
COPY configs/ configs/
COPY src/ src/
COPY api/ api/
COPY scripts/ scripts/
COPY data/knowledge/sources.yaml data/knowledge/qa_eval.yaml data/knowledge/
COPY --from=web /web/dist frontend/dist
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
