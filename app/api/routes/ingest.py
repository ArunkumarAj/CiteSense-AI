from fastapi import APIRouter, UploadFile, File, Form
from typing import List, Optional
from ...services.document_loader import DocumentLoader
from ...services.chunker import TextChunker
from ...core.embeddings import EmbeddingClient
from ...services.index_manager import IndexManager
from ...services.document_classifier import DocumentClassifier
from ...logging.app_logger import get_logger

router = APIRouter()
logger = get_logger()
document_loader = DocumentLoader()
chunker = TextChunker()
embeddings = EmbeddingClient()
index_manager = IndexManager()
classifier = DocumentClassifier()

@router.post("/load-document")
async def load_document(files: List[UploadFile] = File(...), metadata: Optional[str] = Form(None)):
    parsed_metadata = {}
    if metadata:
        import json
        try:
            parsed_metadata = json.loads(metadata)
        except Exception:
            parsed_metadata = {}
    responses = []
    for f in files:
        file_id, file_path, file_name = await document_loader.save_upload_file(f)
        content, file_meta = await document_loader.load_document(file_path)
        index_key, category, index_name = await classifier.classify_text(content)
        combined_meta = {**file_meta, **parsed_metadata}
        chunks = chunker.split(content)
        ids = []
        vecs = []
        metas = []
        texts = []
        for i, c in enumerate(chunks):
            ids.append(f"{file_id}_chunk_{i}")
            metas.append({**combined_meta, "chunk_index": i, "chunk_total": len(chunks), "parent_id": file_id, "category": category, "index_name": index_name})
            texts.append(c)
        vecs = embeddings.embed_documents(texts)
        index_path = await index_manager.add_documents(index_key, ids, vecs, texts, metas)
        responses.append({
            "document_id": file_id,
            "document_name": file_name,
            "index_path": index_path,
            "category": category,
            "index_name": index_name,
            "chunks": len(chunks),
            "success": True
        })
    return responses
