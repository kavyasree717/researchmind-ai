import re  # noqa: F401  (kept for parity; retrieval parsing lives in retrieval_http)
from pydantic import Field
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Database
    database_url: str = "postgresql://researchmind:researchmind@localhost:5432/researchmind"

    # Auth / JWT
    secret_key: str = "your-super-secret-key-change-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24 * 7
    refresh_token_expire_days: int = 30
    refresh_cookie_secure: bool = False
    refresh_cookie_samesite: str = "lax"

    # LLM — legacy primary (overridden by .env; llm.py keeps it tail-only).
    llm_provider: str = "openrouter"
    llm_model: str = "qwen/qwen-2.5-72b-instruct:free"
    llm_base_url: Optional[str] = "https://openrouter.ai/api/v1"
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model_strong: str = "gemini-3.5-flash-lite"
    gemini_model_fast: str = "gemini-flash-lite-latest"
    gemini_preference: list[str] = Field(
        default_factory=lambda: [
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
        ]
    )
    groq_api_key: str = ""
    openrouter_api_key: str = ""
    qwen_api_key: str = ""

    # LLM — per-role routing (from the measured diag_model_choice table).
    llm_model_strong: str = "openai/gpt-oss-120b"
    llm_model_fast: str = "allam-2-7b"

    llm_strong_preference: list[str] = Field(
        default_factory=lambda: [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
        ]
    )
    llm_fast_preference: list[str] = Field(
        default_factory=lambda: [
            "allam-2-7b",
            "openai/gpt-oss-20b",
        ]
    )

    llm_reasoning_models: list[str] = Field(
        default_factory=lambda: [
            "gemini-3.5-flash-lite",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-safeguard-20b",
        ]
    )
    llm_reasoning_effort_default: str = "low"
    llm_json_min_tokens: int = 2500

    llm_skip_as_primary: list[str] = Field(
        default_factory=lambda: [
            "qwen/qwen-2.5-72b-instruct:free",
            "meta-llama/llama-3.1-70b-instruct",
            "meta-llama/llama-3.3-70b-instruct",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "meta-llama/llama-3.1-8b-instruct",
        ]
    )

    # Circuit breaker + quota visibility (Step 5, unchanged).
    llm_groq_tpd_limit: int = 200000
    llm_cooldown_tpd_seconds: int = 300
    llm_cooldown_default_seconds: int = 30

    # Search
    tavily_api_key: str = ""
    openalex_api_key: str = ""

    # --- Retrieval HTTP layer (Step 3a) ---
    tavily_max_results: int = 8

    retrieval_timeout: int = 15
    retrieval_max_retries: int = 3
    # In-process TTL cache keyed by (endpoint, normalized query). Stops the
    # same query refetching across agents/re-runs and freezes ordering.
    retrieval_cache_ttl: int = 900

    # Embeddings / RAG
    embedding_model: str = "all-MiniLM-L6-v2"
    rag_similarity_threshold: float = 0.65
    rag_max_chunks: int = 10

    # App
    app_name: str = "ResearchMind AI"
    debug: bool = True

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "allow"
        case_sensitive = False


settings = Settings()