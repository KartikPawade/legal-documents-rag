FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System deps:
#   build-essential + libpq-dev : psycopg / asyncpg wheels compile cleanly
#   libmagic1                   : unstructured relies on libmagic for mime sniffing
#   libgl1 / libglib2.0-0       : opencv-headless (transitive via unstructured helpers)
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      libpq-dev \
      libmagic1 \
      libgl1 \
      libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first — cached across source-only rebuilds.
COPY pyproject.toml README.md ./
COPY legal_rag ./legal_rag
RUN pip install --upgrade pip && pip install -e .

# unstructured's element classifier uses the small English spaCy model.
# Install at build time so the image is self-contained.
RUN python -m spacy download en_core_web_sm

# Copy the rest of the working tree (scripts, evals, data/raw if present).
COPY scripts ./scripts
COPY evals ./evals
COPY main.py ./main.py

EXPOSE 8080
CMD ["uvicorn", "legal_rag.app:app", "--host", "0.0.0.0", "--port", "8080"]
