from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Core
    data_dir: str = "data/docs"
    index_dir: str = "index"
    top_k: int = 5

    # Embeddings
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # LLM
    provider: str = "none"  # one of: openai, ollama, none
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    ollama_model: str = "llama3.1"

    class Config:
        env_prefix = "RAG_"
        env_file = ".env"


def ensure_dirs(settings: Settings) -> None:
    Path(settings.index_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)

