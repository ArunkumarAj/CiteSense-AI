import os
import hashlib
from typing import Dict, Any, Tuple
from starlette.datastructures import UploadFile
from unstructured.partition.auto import partition
from ..core.config import get_settings

class DocumentLoader:
    def __init__(self):
        s = get_settings()
        self.upload_dir = s.RAW_DIR
        os.makedirs(self.upload_dir, exist_ok=True)
    async def save_upload_file(self, upload_file: UploadFile) -> Tuple[str, str, str]:
        file_id = self._generate_file_id(upload_file.filename)
        path = os.path.join(self.upload_dir, upload_file.filename)
        content = await upload_file.read()
        with open(path, "wb") as f:
            f.write(content)
        return file_id, path, upload_file.filename
    async def load_document(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        elements = partition(filename=file_path, ocr_languages=["eng"])
        text = "\n".join([str(e) for e in elements])
        meta = self._metadata(file_path)
        return text, meta
    def _generate_file_id(self, filename: str) -> str:
        import time
        ts = str(time.time())
        return hashlib.md5(f"{filename}_{ts}".encode()).hexdigest()
    def _metadata(self, file_path: str) -> Dict[str, Any]:
        st = os.stat(file_path)
        return {
            "filename": os.path.basename(file_path),
            "size_bytes": st.st_size
        }

