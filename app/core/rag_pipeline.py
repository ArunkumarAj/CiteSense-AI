import time
from typing import List, Dict, Any, Tuple, Optional
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from .config import get_settings
from .retriever import Retriever
from .memory import MemoryStore

class RAGPipeline:
    def __init__(self, memory_store: MemoryStore):
        self.settings = get_settings()
        self.llm = ChatGroq(groq_api_key=self.settings.GROQ_API_KEY, model_name=self.settings.GROQ_MODEL)
        self.retriever = Retriever()
        self.memory = memory_store
    async def chat(self, query: str, session_id: Optional[str]) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
        t0 = time.time()
        sid = session_id or "default"
        self.memory.add(sid, query)
        docs = await self.retriever.retrieve(query)
        context_parts = []
        max_docs = 3
        max_len = 1500
        for i, d in enumerate(docs[:max_docs]):
            c = d.get("content", "")
            if len(c) > max_len:
                c = c[:max_len] + "..."
            context_parts.append(f"Document {i+1} (id={d.get('doc_id','')}):\n{c}")
        context = "\n\n".join(context_parts) if context_parts else "No documents retrieved."
        sys = "You are a helpful assistant. Use retrieved documents. If unknown, say you don't know. Always cite document IDs."
        mem = "\n".join(self.memory.get(sid))
        prompt = f"Session memory:\n{mem}\n\nUser question: {query}\n\nRetrieved documents:\n{context}\n\nProvide a helpful response."
        messages = [SystemMessage(content=sys), HumanMessage(content=prompt)]
        resp = await self.llm.ainvoke(messages)
        reply = resp.content
        citations = [{"index": d["index"], "doc_id": d["doc_id"], "span": {"chunk_index": d["metadata"].get("chunk_index", 0), "chunk_total": d["metadata"].get("chunk_total", 1)}, "category": d["metadata"].get("category"), "index_name": d["metadata"].get("index_name")} for d in docs]
        t1 = time.time()
        prompt_tokens = len(prompt.split())
        completion_tokens = len(reply.split())
        timing = {"latency_ms": int((t1 - t0) * 1000), "tokens": {"prompt": prompt_tokens, "completion": completion_tokens}}
        return reply, citations, timing
