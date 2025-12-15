FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY . /app
ENV DATA_DIR=/app/rag-assistant/data
EXPOSE 8000
EXPOSE 8501
CMD ["bash","-lc","uvicorn app.api.main:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app/app.py --server.port 8501 --server.headless true"]
