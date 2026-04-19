FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      libpq-dev \
      poppler-utils \
      tesseract-ocr \
      libgl1 \
      libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY legal_rag ./legal_rag
RUN pip install --upgrade pip && pip install -e .

EXPOSE 8080
CMD ["uvicorn", "legal_rag.app:app", "--host", "0.0.0.0", "--port", "8080"]
