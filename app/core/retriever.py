from typing import List, Dict, Any
from .embeddings import EmbeddingClient
from ..services.index_manager import IndexManager
from ..services.document_classifier import DocumentClassifier

class Retriever:
    def __init__(self):
        self.emb = EmbeddingClient()
        self.index = IndexManager()
        self.classifier = DocumentClassifier()
    async def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q = self.emb.embed_query(query)
        try:
            index_key, _, _ = await self.classifier.classify_text(query)
            res = self.index.search_in(index_key, q, top_k=top_k)
            if res:
                return res
        except Exception:
            pass
        return self.index.search_all(q, top_k=top_k)
