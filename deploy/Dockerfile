# OncoVision Dockerfile
# Local: docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
# Production HTTPS: add deploy/docker-compose.production.yml as documented in docs/docker_deployment.md

# CPU-only web runtime by default; Compose does not configure GPU passthrough.
FROM python:3.11-slim-bookworm AS base

# Install system dependencies (deduplicated packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgl1 \
    ffmpeg \
    git curl wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Set Python path
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV ONCOVISION_HOST=0.0.0.0

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Copy requirements first for better caching (web-only: lighter, no PySide6/whisper)
COPY requirements/requirements-web.txt .

# Install the lock-aligned CPU PyTorch wheels before the web dependencies.
# This avoids pulling several gigabytes of CUDA libraries into the default web image.
RUN pip install --no-cache-dir \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch==2.15.0+cpu" "torchvision==0.29.2+cpu" && \
    pip install --no-cache-dir -r requirements-web.txt

# Copy source code (after pip for better layer caching)
COPY . .

# Create necessary directories
RUN mkdir -p \
    models/pretrained/cancers \
    models/trained \
    models/exported \
    output/medical/reports \
    output/medical/processed_images \
    output/medical/overlays \
    output/medical/heatmaps \
    output/medical/exports \
    output/medical/captures \
    output/chat_captures \
    data \
    assets/icons \
    runs

# Create .gitkeep files for empty directories
RUN touch \
    models/pretrained/cancers/.gitkeep \
    models/trained/.gitkeep \
    models/exported/.gitkeep \
    output/medical/reports/.gitkeep \
    output/medical/processed_images/.gitkeep \
    output/medical/overlays/.gitkeep \
    output/medical/heatmaps/.gitkeep \
    output/medical/exports/.gitkeep \
    output/medical/captures/.gitkeep \
    output/chat_captures/.gitkeep \
    runs/.gitkeep

# Create non-root user
RUN useradd -m -u 1000 -s /bin/bash appuser && \
    chown -R appuser:appuser /app

USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/healthz || exit 1

# Run the ASGI web server inside the container; use Docker Compose for host ports and persistent volumes.
CMD ["python", "-m", "uvicorn", "entrypoints.web_app:app", "--host", "0.0.0.0", "--port", "8000"]