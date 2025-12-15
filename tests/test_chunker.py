import os, sys
sys.path.append(os.path.abspath("rag-assistant"))
from app.services.chunker import TextChunker

def test_chunker_basic():
    c = TextChunker()
    text = "a " * 5000
    chunks = c.split(text)
    assert isinstance(chunks, list)
    assert len(chunks) >= 1
    assert all(isinstance(x, str) for x in chunks)
