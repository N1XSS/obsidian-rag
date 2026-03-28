from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    vault_bridge_url: str = os.getenv("VAULT_BRIDGE_URL", "http://localhost:8420")
    vault_bridge_api_key: str = os.getenv("VAULT_BRIDGE_API_KEY", "")

    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "obsidian_vault")

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    embedding_dimensions: int = int(os.getenv("EMBEDDING_DIMENSIONS", "3072"))

    couchdb_url: str = os.getenv("COUCHDB_URL", "http://localhost:5984")
    couchdb_user: str = os.getenv("COUCHDB_USER", "admin")
    couchdb_password: str = os.getenv("COUCHDB_PASSWORD", "")
    couchdb_db: str = os.getenv("COUCHDB_DB", "obsidian-livesync")

    api_key: str = os.getenv("API_KEY", "")
    api_port: int = int(os.getenv("API_PORT", "8430"))

    chunk_max_chars: int = int(os.getenv("CHUNK_MAX_CHARS", "1500"))
    chunk_overlap_chars: int = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))

    batch_size: int = int(os.getenv("BATCH_SIZE", "50"))
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "100"))


settings = Settings()
