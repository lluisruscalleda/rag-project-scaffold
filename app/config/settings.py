"""Application settings loaded from environment / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(ROOT_DIR / ".env", ROOT_DIR / ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    rate_limit_per_minute: int = 60

    # Postgres + pgvector
    database_url: str = (
        "postgresql+psycopg://rag:rag@localhost:5432/rag"
    )
    embedding_dimensions: int = 768
    use_in_memory_vectorstore: bool = False

    # OpenAI-compatible embeddings / LLM (default: Ollama in compose)
    llm_api_key: str = ""
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"

    # Refusonline live API (requires Refusonline permissions + API key)
    refusonline_api_base_url: str = "http://127.0.0.1:18061"
    refusonline_api_timeout_seconds: float = 15.0
    refusonline_api_key: str = Field(default="", repr=False)

    # Corpus paths
    help_json_dir: Path = Field(default_factory=lambda: ROOT_DIR / "data" / "help")
    corpus_dir: Path = Field(default_factory=lambda: ROOT_DIR / "data" / "corpus")
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieve_top_k: int = 6

    def model_post_init(self, __context: object) -> None:
        # Resolve relative corpus paths against project root.
        if not self.help_json_dir.is_absolute():
            object.__setattr__(self, "help_json_dir", ROOT_DIR / self.help_json_dir)
        if not self.corpus_dir.is_absolute():
            object.__setattr__(self, "corpus_dir", ROOT_DIR / self.corpus_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
