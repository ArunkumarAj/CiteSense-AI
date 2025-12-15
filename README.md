# RAG Assistant

## Overview
Retrieval Augmented Generation over PDF documents with ingestion, chunking, embeddings, retrieval, answer generation, source citations, metrics, and a minimal UI.

## Folder Structure
rag-assistant/
- app/
  - api/
    - routes/
      - ingest.py
      - chat.py
    - main.py
  - core/
    - config.py
    - memory.py
    - rag_pipeline.py
    - embeddings.py
    - retriever.py
    - metrics.py
  - services/
    - document_loader.py
    - chunker.py
    - index_manager.py
  - logging/
    - app_logger.py
    - metrics_logger.py
- streamlit_app/
  - app.py
- data/
  - raw_docs/
  - index/
- evaluation/
  - rag_metrics.csv
- env/
  - .env
- tests/
- Dockerfile
- requirements.txt
- pyproject.toml

## Environment Setup (uv)
- Install uv
- Create environment
- Install dependencies

## Run FastAPI
- `uvicorn app.api.main:app --reload`
- Swagger: `http://localhost:8000/docs`

## Run Streamlit
- `streamlit run streamlit_app/app.py`

## Sample Requests
- POST `/api/load-document` multipart with `files` and optional `metadata`
- POST `/api/chat` with query params `query`, `session_id`

## Docker
- Build: `docker build -t rag-assistant -f Dockerfile .`
- Run: `docker run -p 8000:8000 -p 8501:8501 rag-assistant`

## Evaluation
- Metrics logged per chat in `evaluation/rag_metrics.csv`
- Includes latency, tokens, retrieval, context, generation, faithfulness, overall usefulness

## Trade-offs & Scalability
- FAISS local index for simplicity
- Switch to scalable vector DB for multi-user
- Stream processing for large PDFs
