import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load env from rag-assistant/env/.env explicitly (works when folder is copied standalone)
_ENV_PATH = Path(__file__).resolve().parents[2] / "env" / ".env"
if _ENV_PATH.exists():
    load_dotenv(dotenv_path=_ENV_PATH, override=True)
else:
    load_dotenv(override=True)

class Settings(BaseSettings):
    DATA_DIR: str = os.getenv("DATA_DIR", "rag-assistant/data")
    RAW_DIR: str = os.path.join(DATA_DIR, "raw_docs")
    INDEX_DIR: str = os.path.join(DATA_DIR, "index")
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    LANGSMITH_TRACING: str = os.getenv("LANGCHAIN_TRACING_V2", "false")
    LANGSMITH_API_KEY: str = os.getenv("LANGCHAIN_API_KEY", "")
    LANGSMITH_PROJECT: str = os.getenv("LANGCHAIN_PROJECT", "rag-assistant")

def get_settings():
    return Settings()
