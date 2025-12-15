from fastapi.testclient import TestClient
import os, sys
sys.path.append(os.path.abspath("rag-assistant"))
from app.api.main import app

def test_health():
    c = TestClient(app)
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
