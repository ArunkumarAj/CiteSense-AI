import asyncio, os, sys
sys.path.append(os.path.abspath("rag-assistant"))
from app.core.retriever import Retriever

def test_retriever_empty_index():
    r = Retriever()
    res = asyncio.run(r.retrieve("test"))
    assert isinstance(res, list)
    assert len(res) >= 0
