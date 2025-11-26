"""Application configuration using Pydantic Settings."""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # OpenRouter API Configuration
    openrouter_api_key: str
    embedding_model: str = "baai/bge-large-en-v1.5"
    
    # Pinecone Configuration
    pinecone_api_key: str
    pinecone_environment: Optional[str] = None  # Not required for Pinecone v5, kept for compatibility
    pinecone_index_name: str = "faq-index"
    
    # Google Gemini API Configuration
    google_api_key: str
    generation_model: str = "gemini-2.0-flash-exp"  # Note: Update to gemini-2.5-flash when available
    
    # RAG Configuration
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()

