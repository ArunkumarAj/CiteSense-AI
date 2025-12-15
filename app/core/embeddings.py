from langchain_huggingface import HuggingFaceEmbeddings
from .config import get_settings

class EmbeddingClient:
    def __init__(self, model_name: str | None = None):
        s = get_settings()
        self.model = model_name or s.EMBEDDING_MODEL
        self.client = HuggingFaceEmbeddings(model_name=self.model)
    def embed_documents(self, texts):
        return self.client.embed_documents(texts)
    def embed_query(self, text):
        return self.client.embed_query(text)

