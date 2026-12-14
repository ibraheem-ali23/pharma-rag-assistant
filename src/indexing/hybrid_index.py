"""Hybrid (dense + BM25) leaflet index with Reciprocal Rank Fusion and section-intent boosting."""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.brands import BrandResolver, get_resolver
from src.config import INDEX_DIR, LEAFLETS_DIR
from src.indexing.bm25_store import BM25Store
from src.indexing.chunker import chunk_leaflet, load_leaflets
from src.indexing.embeddings import Embedder, get_embedder
from src.indexing.query_analysis import QueryAnalysis, analyze_query
from src.indexing.sections import SECTION_LABELS_AR, SECTION_LABELS_EN
from src.indexing.vector_store import VectorStore
from src.models import Chunk, Leaflet, SourceType

CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"
RRF_K = 60
SECTION_BOOST = 1.5
CANDIDATES = 60


def dense_text(chunk: Chunk) -> str:
    return f"{chunk.display_name} — {SECTION_LABELS_EN[chunk.section]}: {chunk.text}"


def sparse_text(chunk: Chunk) -> str:
    header = " ".join([
        chunk.display_name, chunk.drug_generic.replace("_", " "), *chunk.brand_names,
        SECTION_LABELS_EN[chunk.section], SECTION_LABELS_AR[chunk.section],
    ])
    return f"{header}\n{chunk.text}"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    dense_rank: int | None
    sparse_rank: int | None


class HybridIndex:
    def __init__(
        self,
        index_dir: Path = INDEX_DIR,
        embedder: Embedder | None = None,
        resolver: BrandResolver | None = None,
    ) -> None:
        self.index_dir = index_dir
        self.embedder = embedder or get_embedder()
        self.resolver = resolver or get_resolver()
        self.vectors = VectorStore(index_dir)
        self.chunks: dict[str, Chunk] = {}
        self.bm25: BM25Store | None = None

    # ------------------------------------------------------------------ build / persist
    def build(self, leaflets_dir: Path = LEAFLETS_DIR) -> dict[str, object]:
        t0 = time.perf_counter()
        chunks: list[Chunk] = []
        for leaflet, path in load_leaflets(leaflets_dir):
            brands = sorted(set(self.resolver.brands_for(leaflet.drug_generic)) | set(leaflet.us_brand_names[:5]))
            chunks += chunk_leaflet(leaflet, source_file=path.name, brand_names=brands)
        self.vectors.reset()
        self._index_chunks(chunks, replace=True)
        manifest = self._write_manifest(time.perf_counter() - t0)
        return manifest

    def add_leaflet(self, leaflet: Leaflet, source_file: str, source_type: SourceType = "user_upload") -> int:
        """Incrementally index one leaflet (e.g. a user-uploaded PDF). Returns chunks added."""
        brands = self.resolver.brands_for(leaflet.drug_generic)
        new = chunk_leaflet(leaflet, source_file=source_file, brand_names=brands, source_type=source_type)
        self._index_chunks(new, replace=False)
        self._write_manifest(0.0)
        return len(new)

    def _index_chunks(self, chunks: list[Chunk], replace: bool) -> None:
        if not chunks:
            return
        embeddings = self.embedder.embed([dense_text(c) for c in chunks])
        self.vectors.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
        )
        if replace:
            self.chunks = {}
        self.chunks.update({c.chunk_id: c for c in chunks})
        ordered = list(self.chunks.values())
        self.bm25 = BM25Store.build([c.chunk_id for c in ordered], [sparse_text(c) for c in ordered])
        self.bm25.save(self.index_dir)
        with (self.index_dir / CHUNKS_FILE).open("w", encoding="utf-8") as fh:
            for c in ordered:
                fh.write(c.model_dump_json() + "\n")

    def _write_manifest(self, build_seconds: float) -> dict[str, object]:
        manifest: dict[str, object] = {
            "embedding_model": self.embedder.model_name,
            "num_drugs": len({c.drug_generic for c in self.chunks.values()}),
            "num_chunks": len(self.chunks),
            "vector_count": self.vectors.count(),
            "chunks_per_section": dict(Counter(c.section for c in self.chunks.values())),
            "source_types": dict(Counter(c.source_type for c in self.chunks.values())),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "build_seconds": round(build_seconds, 1),
        }
        (self.index_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR, **kwargs: object) -> "HybridIndex":
        idx = cls(index_dir, **kwargs)  # type: ignore[arg-type]
        with (index_dir / CHUNKS_FILE).open(encoding="utf-8") as fh:
            idx.chunks = {c.chunk_id: c for c in (Chunk.model_validate_json(line) for line in fh if line.strip())}
        idx.bm25 = BM25Store.load(index_dir)
        return idx

    @staticmethod
    def exists(index_dir: Path = INDEX_DIR) -> bool:
        return all((index_dir / f).exists() for f in (CHUNKS_FILE, MANIFEST_FILE, BM25Store.FILENAME))

    def manifest(self) -> dict[str, object]:
        return json.loads((self.index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ retrieval
    def analyze(self, query: str) -> QueryAnalysis:
        return analyze_query(query, self.resolver)

    def dense_search(self, query: str, top_k: int = CANDIDATES, drugs: list[str] | None = None) -> list[tuple[str, float]]:
        return self.vectors.search(self.embedder.embed_query(query), top_k=top_k, drugs=drugs)

    def sparse_search(self, query: str, top_k: int = CANDIDATES, drugs: list[str] | None = None) -> list[tuple[str, float]]:
        assert self.bm25 is not None, "index not built/loaded"
        allowed = {cid for cid, c in self.chunks.items() if c.drug_generic in drugs} if drugs else None
        return self.bm25.search(query, top_k=top_k, allowed_ids=allowed)

    def search(
        self,
        query: str,
        top_k: int = 8,
        drugs: list[str] | None = None,
        sections: list[str] | None = None,
        use_query_analysis: bool = True,
    ) -> list[SearchResult]:
        """Hybrid retrieval: dense + BM25 fused with RRF; detected drugs filter, detected sections boost."""
        analysis = self.analyze(query) if use_query_analysis else None
        drug_filter = drugs if drugs is not None else (analysis.drugs if analysis and analysis.drugs else None)
        section_boost = set(sections if sections is not None else (analysis.sections if analysis else []))
        dense_q = analysis.dense_query if analysis else query
        sparse_q = analysis.sparse_query if analysis else query

        dense = self.dense_search(dense_q, drugs=drug_filter)
        sparse = self.sparse_search(sparse_q, drugs=drug_filter)

        fused: dict[str, float] = {}
        d_rank = {cid: r for r, (cid, _) in enumerate(dense, 1)}
        s_rank = {cid: r for r, (cid, _) in enumerate(sparse, 1)}
        for cid in d_rank.keys() | s_rank.keys():
            score = sum(1.0 / (RRF_K + r[cid]) for r in (d_rank, s_rank) if cid in r)
            if section_boost and self.chunks[cid].section in section_boost:
                score *= SECTION_BOOST
            fused[cid] = score

        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [SearchResult(self.chunks[cid], s, d_rank.get(cid), s_rank.get(cid)) for cid, s in best]
