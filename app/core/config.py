from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:latest"
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    # Upload and parsing safety limits
    max_upload_mb: int = Field(default=20, ge=1)
    max_pdf_pages: int = Field(default=100, ge=1)
    max_slides: int = Field(default=150, ge=1)
    max_unzipped_mb: int = Field(default=100, ge=1)
    max_zip_entries: int = Field(default=1000, ge=1)
    max_zip_compression_ratio: int = Field(default=100, ge=1)

    # Scanned PDF OCR settings (processed in RAM via Tesseract stdin/stdout)
    ocr_enabled: bool = True
    ocr_language: str = "eng"
    ocr_dpi: int = Field(default=200, ge=72, le=400)
    ocr_timeout_seconds: int = Field(default=30, ge=1)
    ocr_min_text_chars: int = Field(default=20, ge=0)
    tesseract_cmd: str = ""

    # In-memory session settings (Part 3)
    session_cookie_name: str = "private_rag_session"
    session_ttl_minutes: int = Field(default=30, ge=1)
    session_cleanup_interval_seconds: int = Field(default=60, ge=5)
    # None = auto-detect (Secure=True on HTTPS, Secure=False on HTTP localhost)
    session_cookie_secure: bool | None = None

    # Chunking, embeddings, and FAISS search settings (Part 3)
    chunk_size_tokens: int = Field(default=400, ge=50, le=512)
    chunk_overlap_tokens: int = Field(default=60, ge=0, le=256)
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, ge=1)
    search_default_top_k: int = Field(default=5, ge=1)
    search_max_top_k: int = Field(default=20, ge=1)

    # RAG question answering & summarization settings (Part 4)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_max_history_turns: int = Field(default=4, ge=0, le=20)
    rag_min_relevance_score: float = Field(default=0.25, ge=-1.0, le=1.0)
    ollama_timeout_seconds: int = Field(default=120, ge=5)
    ollama_num_ctx: int = Field(default=8192, ge=1024, le=131072)
    preload_embedding_model: bool = True
    summarize_section_max_chars: int = Field(default=6000, ge=500)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_unzipped_bytes(self) -> int:
        return self.max_unzipped_mb * 1024 * 1024

    @property
    def session_ttl_seconds(self) -> int:
        return self.session_ttl_minutes * 60

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
