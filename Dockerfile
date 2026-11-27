# Multi-stage Dockerfile for ForgeAI (FastAPI Backend + Vite Frontend)

FROM node:20-alpine AS frontend-builder
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim AS runner
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --upgrade pip && \
    pip install .

# Copy built frontend from previous stage
COPY --from=frontend-builder /web/dist /app/web/dist

# Expose FastAPI port
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "forgeai.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
