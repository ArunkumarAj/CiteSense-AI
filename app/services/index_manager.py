import os
import pickle
from typing import List, Dict, Any, Tuple
import faiss
import numpy as np
from ..core.config import get_settings

class IndexManager:
    def __init__(self):
        s = get_settings()
        self.index_dir = s.INDEX_DIR
        os.makedirs(self.index_dir, exist_ok=True)
    def _paths(self, index_key: str) -> Tuple[str, str]:
        base = os.path.join(self.index_dir, index_key)
        os.makedirs(base, exist_ok=True)
        return os.path.join(base, "index.faiss"), os.path.join(base, "index.pkl")
    async def add_documents(self, index_key: str, ids: List[str], vectors: List[List[float]], texts: List[str], metadata: List[Dict[str, Any]]) -> str:
        faiss_path, pkl_path = self._paths(index_key)
        if os.path.exists(faiss_path) and os.path.exists(pkl_path):
            index = faiss.read_index(faiss_path)
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
        else:
            dim = len(vectors[0])
            index = faiss.IndexFlatL2(dim)
            data = {"ids": [], "contents": [], "metadata": []}
        arr = np.array(vectors, dtype=np.float32)
        index.add(arr)
        for m in metadata:
            m["classifier_index_key"] = index_key
        data["ids"].extend(ids)
        data["contents"].extend(texts)
        data["metadata"].extend(metadata)
        faiss.write_index(index, faiss_path)
        with open(pkl_path, "wb") as f:
            pickle.dump(data, f)
        return os.path.dirname(faiss_path)
    def search_in(self, index_key: str, query_vec: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        faiss_path, pkl_path = self._paths(index_key)
        if not (os.path.exists(faiss_path) and os.path.exists(pkl_path)):
            return []
        index = faiss.read_index(faiss_path)
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        D, I = index.search(np.array([query_vec], dtype=np.float32), top_k)
        res = []
        for dist, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(data["ids"]):
                continue
            res.append({
                "doc_id": data["ids"][idx],
                "content": data["contents"][idx],
                "metadata": data["metadata"][idx],
                "distance": float(dist),
                "index": os.path.dirname(faiss_path),
            })
        res.sort(key=lambda x: x["distance"])
        return res[:top_k]
    def search_all(self, query_vec: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for root, dirs, files in os.walk(self.index_dir):
            if "index.faiss" in files and "index.pkl" in files:
                faiss_path = os.path.join(root, "index.faiss")
                pkl_path = os.path.join(root, "index.pkl")
                try:
                    index = faiss.read_index(faiss_path)
                    with open(pkl_path, "rb") as f:
                        data = pickle.load(f)
                    D, I = index.search(np.array([query_vec], dtype=np.float32), top_k)
                    for dist, idx in zip(D[0], I[0]):
                        if idx < 0 or idx >= len(data["ids"]):
                            continue
                        results.append({
                            "doc_id": data["ids"][idx],
                            "content": data["contents"][idx],
                            "metadata": data["metadata"][idx],
                            "distance": float(dist),
                            "index": root,
                        })
                except Exception:
                    pass
        results.sort(key=lambda x: x["distance"])
        return results[:top_k]
