"""Single source of truth for every configurable knob.

All settings live here and are loaded from environment variables (prefix
``LEGAL_RAG__``) or a ``.env`` file. Access via ``get_settings()`` which is
cached — construct once, share everywhere.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    # "anthropic" | "openai" — switches provider for all four roles at once.
    provider: str = "anthropic"

    # Anthropic defaults (SPEC §2). When provider=openai, override via env.
    planner_model: str = "claude-opus-4-7"
    worker_model: str = "claude-sonnet-4-6"
    verifier_model: str = "claude-sonnet-4-6"
    guardrail_model: str = "claude-haiku-4-5-20251001"

    planner_max_tokens: int = 4096
    worker_max_tokens: int = 4096
    verifier_max_tokens: int = 2048
    temperature: float = 0.0


class EmbeddingSettings(BaseSettings):
    # "voyage" | "openai" — Voyage voyage-law-2 is legal-tuned (recommended for
    # prod). OpenAI text-embedding-3-large/-small is a fine generic fallback
    # when only an OpenAI key is available.
    provider: str = "voyage"
    model: str = "voyage-law-2"
    dimensions: int = 1024
    batch_size: int = 64


class RerankerSettings(BaseSettings):
    provider: str = "cohere"  # cohere | bge
    # Cohere's current flagship reranker (was "rerank-3" in the SPEC; the real
    # API model ID is rerank-v3.5). bge-reranker-v2-m3 for local fallback.
    model: str = "rerank-v3.5"
    top_n: int = 8


class QdrantSettings(BaseSettings):
    url: str = "http://localhost:6333"
    api_key: SecretStr | None = None
    collection: str = "legal_chunks_v1"
    timeout_s: float = 30.0


class PostgresSettings(BaseSettings):
    dsn: str = "postgresql+asyncpg://legal:legal@localhost:55432/legal_rag"
    pool_size: int = 10
    max_overflow: int = 20


class RetrievalSettings(BaseSettings):
    dense_top_k: int = 40
    sparse_top_k: int = 40
    fused_top_k: int = 30
    final_top_k: int = 8
    rrf_k: int = 60  # constant for Reciprocal Rank Fusion


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    max_turns: int = 12
    max_retries_on_verifier_fail: int = 1
    enable_checkpointer: bool = True


class IngestionSettings(BaseSettings):
    schema_version: int = 1
    chunk_target_tokens: int = 500
    # Section-aware chunking already preserves context via section_path, so
    # aggressive overlap wastes rerank budget and creates near-duplicates.
    # Lowered from 75 to 40 after MinHash dedup was added.
    chunk_overlap_tokens: int = 40
    # MinHash Jaccard threshold above which two chunks are treated as duplicates.
    dedup_jaccard_threshold: float = 0.85
    ocr_fallback_threshold_chars: int = 100
    dict_word_ratio_min: float = 0.55
    ingest_concurrency: int = 4
    # --- parent/child chunk sizing ---
    # Target size for PARENT chunks (returned to the synthesizer for context).
    parent_target_tokens: int = 900
    # Target size for CHILD chunks (what gets dense-embedded and searched).
    child_target_tokens: int = 250
    child_overlap_tokens: int = 30
    # If a section is smaller than this, it becomes a single self-parent chunk
    # (no children, embedded directly).
    standalone_max_tokens: int = 450
    # Whether to run Anthropic-style contextual retrieval (LLM per-chunk context).
    enable_contextual_retrieval: bool = True
    # Whether to extract proposition chunks (HELD / We conclude …).
    enable_proposition_extraction: bool = True


class ObservabilitySettings(BaseSettings):
    enable_langsmith: bool = False
    enable_prometheus: bool = True
    enable_otel: bool = False
    service_name: str = "legal-rag"


class ServiceSettings(BaseSettings):
    api_key: SecretStr = SecretStr("dev-key-change-me")
    rate_limit_per_min: int = 60
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_question_chars: int = 4000


class Settings(BaseSettings):
    """Root settings. Nested models are loaded via ``LEGAL_RAG__<section>__<field>``."""

    model_config = SettingsConfigDict(
        env_prefix="LEGAL_RAG__",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    voyage_api_key: SecretStr | None = Field(default=None, alias="VOYAGE_API_KEY")
    cohere_api_key: SecretStr | None = Field(default=None, alias="COHERE_API_KEY")
    langsmith_api_key: SecretStr | None = Field(default=None, alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="legal-rag", alias="LANGSMITH_PROJECT")

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = Field(default_factory=lambda: Path("data"))
    environment: str = "development"

    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    obs: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    service: ServiceSettings = Field(default_factory=ServiceSettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
