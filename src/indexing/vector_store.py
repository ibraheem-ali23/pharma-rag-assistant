"""Persistent dense vector store (ChromaDB, cosine) with caller-supplied embeddings."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings

COLLECTION = "pharmalens_leaflets"
_ADD_BATCH = 1000


class VectorStore:
    def __init__(self, index_dir: Path, collection: str = COLLECTION) -> None:
        self.path = index_dir / "chroma"
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.path), settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True)
        )
        self._name = collection
        self._col = self._client.get_or_create_collection(
            name=collection, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )

    def reset(self) -> None:
        self._client.delete_collection(self._name)
        self._col = self._client.get_or_create_collection(
            name=self._name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )

    def count(self) -> int:
        return self._col.count()

    def add(self, ids: list[str], embeddings: np.ndarray, documents: list[str], metadatas: list[dict[str, Any]]) -> None:
        for start in range(0, len(ids), _ADD_BATCH):
            end = start + _ADD_BATCH
            self._col.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end].tolist(),
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

    def search(
        self, query_embedding: np.ndarray, top_k: int = 50, drugs: list[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return [(chunk_id, cosine_similarity)] best first, optionally restricted to given drugs."""
        where: dict[str, Any] | None = None
        if drugs:
            where = {"drug_generic": drugs[0]} if len(drugs) == 1 else {"drug_generic": {"$in": drugs}}
        res = self._col.query(
            query_embeddings=[query_embedding.tolist()], n_results=top_k, where=where, include=["distances"]
        )
        ids = res["ids"][0]
        dists = res["distances"][0] if res.get("distances") else [0.0] * len(ids)
        return [(cid, 1.0 - float(d)) for cid, d in zip(ids, dists)]
