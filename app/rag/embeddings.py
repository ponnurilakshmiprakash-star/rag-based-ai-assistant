from __future__ import annotations

import threading

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.embeddings import Embeddings


class LocalEmbeddings(Embeddings):
    """LangChain embeddings backed by Chroma's local all-MiniLM-L6-v2 ONNX model.

    No API key and no PyTorch install are needed. The first call downloads the
    model (about 80 MB) into the local Chroma cache.
    """

    def __init__(self) -> None:
        self._fn = DefaultEmbeddingFunction()
        self._lock = threading.Lock()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            vectors = self._fn(list(texts))
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
