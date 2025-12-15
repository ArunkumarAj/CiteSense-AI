import os
import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes.ingest import router as ingest_router
from .routes.chat import router as chat_router
from ..core.config import get_settings
from ..logging.app_logger import get_logger
from ..core.memory import MemoryStore

settings = get_settings()
logger = get_logger()
app = FastAPI(title="RAG Assistant", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
memory_store = MemoryStore()
app.include_router(ingest_router, prefix="/api")
app.include_router(chat_router, prefix="/api")

@app.get("/health")
async def health():
    return {"status": "ok"}

