from langchain_text_splitters import RecursiveCharacterTextSplitter
from ..core.config import get_settings

class TextChunker:
    def __init__(self):
        s = get_settings()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=s.CHUNK_SIZE,
            chunk_overlap=s.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )
    def split(self, text: str):
        return self.splitter.split_text(text) or [text]

