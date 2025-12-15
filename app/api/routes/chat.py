from fastapi import APIRouter, Query
from typing import Optional
from ...core.rag_pipeline import RAGPipeline
from ...core.memory import MemoryStore
from ...logging.app_logger import get_logger
from ...core.metrics import MetricsEvaluator
from ...logging.metrics_logger import MetricsCSVLogger

router = APIRouter()
logger = get_logger()
memory_store = MemoryStore()
pipeline = RAGPipeline(memory_store=memory_store)
metrics = MetricsEvaluator()
metrics_logger = MetricsCSVLogger()

@router.post("/chat")
async def chat(query: str = Query(...), session_id: Optional[str] = Query(None)):
    reply, citations, timing = await pipeline.chat(query=query, session_id=session_id)
    eval_result = await metrics.evaluate(query=query, answer=reply, citations=citations)
    eval_result["latency_ms"] = timing.get("latency_ms", 0)
    eval_result["tokens"] = timing.get("tokens", {})
    metrics_logger.log(eval_result)
    return {
        "reply": reply,
        "citations": citations,
        "metrics": eval_result,
        "latency_ms": timing["latency_ms"],
        "tokens": timing.get("tokens", {})
    }
