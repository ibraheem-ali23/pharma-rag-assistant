"""Lightweight multilingual ONNX embeddings via fastembed (no PyTorch)."""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np
from fastembed import TextEmbedding

from src.config import MODEL_CACHE_DIR, get_settings


class Embedder:
    def __init__(self, model_name: str | None = None, batch_size: int = 64) -> None:
        self.model_name = model_name or get_settings().embedding_model
        self.batch_size = batch_size
        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=self.model_name, cache_dir=str(MODEL_CACHE_DIR))

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        vectors = np.asarray(list(self._model.embed(list(texts), batch_size=self.batch_size)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    @property
    def dim(self) -> int:
        return int(self.embed(["dimension probe"]).shape[1])


@lru_cache(maxsize=2)
def get_embedder(model_name: str | None = None) -> Embedder:
    return Embedder(model_name)
