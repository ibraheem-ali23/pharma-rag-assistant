"""Hybrid (dense + BM25) leaflet index with Reciprocal Rank Fusion and section-intent boosting."""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Sequence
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
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or get_embedder()
        self.resolver = resolver or get_resolver()
        self.vectors = VectorStore(index_dir)
        self.chunks: dict[str, Chunk] = {}
        self.bm25: BM25Store | None = None

    # ------------------------------------------------------------------ build / persist
    def build(self, leaflets_dir: Path = LEAFLETS_DIR) -> dict[str, object]:
        """Full rebuild from openFDA leaflets (user uploads are re-added by the uploader)."""
        t0 = time.perf_counter()
        chunks: list[Chunk] = []
        for leaflet, path in load_leaflets(leaflets_dir):
            brands = sorted(set(self.resolver.brands_for(leaflet.drug_generic)) | set(leaflet.us_brand_names[:5]))
            chunks += chunk_leaflet(leaflet, source_file=path.name, brand_names=brands)
        self.vectors.reset()
        self.chunks = {}
        self.bm25 = None
        self._append_chunks(chunks)
        return self._write_manifest(time.perf_counter() - t0)

    def add_leaflet(
        self,
        leaflet: Leaflet,
        source_file: str,
        source_type: SourceType = "user_upload",
        id_prefix: str = "",
    ) -> list[Chunk]:
        """Incrementally index ONE leaflet: only its new chunks are embedded, upserted and BM25-appended."""
        brands = self.resolver.brands_for(leaflet.drug_generic)
        new = chunk_leaflet(
            leaflet, source_file=source_file, brand_names=brands, source_type=source_type, id_prefix=id_prefix
        )
        self._append_chunks(new)
        self._write_manifest(0.0)
        return new

    def _append_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        embeddings = self.embedder.embed([dense_text(c) for c in chunks])
        self.vectors.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
        )
        ids, texts = [c.chunk_id for c in chunks], [sparse_text(c) for c in chunks]
        if self.bm25 is None:
            self.bm25 = BM25Store.build(ids, texts)
        else:
            self.bm25.add(ids, texts)
        self.bm25.save(self.index_dir)

        rewrite = any(c.chunk_id in self.chunks for c in chunks)
        self.chunks.update({c.chunk_id: c for c in chunks})
        path = self.index_dir / CHUNKS_FILE
        if rewrite or not path.exists() or len(self.chunks) == len(chunks):
            with path.open("w", encoding="utf-8", newline="\n") as fh:
                for c in self.chunks.values():
                    fh.write(c.model_dump_json() + "\n")
        else:  # append-only: existing chunk records are never rewritten
            with path.open("a", encoding="utf-8", newline="\n") as fh:
                for c in chunks:
                    fh.write(c.model_dump_json() + "\n")

    def _write_manifest(self, build_seconds: float) -> dict[str, object]:
        previous = self.manifest() if (self.index_dir / MANIFEST_FILE).exists() else {}
        manifest: dict[str, object] = {
            "embedding_model": self.embedder.model_name,
            "num_drugs": len({c.drug_generic for c in self.chunks.values()}),
            "num_chunks": len(self.chunks),
            "vector_count": self.vectors.count(),
            "chunks_per_section": dict(Counter(c.section for c in self.chunks.values())),
            "source_types": dict(Counter(c.source_type for c in self.chunks.values())),
            "built_at": previous.get("built_at", time.strftime("%Y-%m-%dT%H:%M:%S")) if not build_seconds
            else time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "build_seconds": round(build_seconds, 1) if build_seconds else previous.get("build_seconds", 0.0),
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

    def drugs(self) -> set[str]:
        return {c.drug_generic for c in self.chunks.values()}

    # ------------------------------------------------------------------ retrieval
    def analyze(self, query: str) -> QueryAnalysis:
        return analyze_query(query, self.resolver)

    def dense_search(self, query: str, top_k: int = CANDIDATES, drugs: list[str] | None = None) -> list[tuple[str, float]]:
        hits = self.vectors.search(self.embedder.embed_query(query), top_k=top_k, drugs=drugs)
        return [(cid, s) for cid, s in hits if cid in self.chunks]

    def sparse_search(self, query: str, top_k: int = CANDIDATES, drugs: list[str] | None = None) -> list[tuple[str, float]]:
        assert self.bm25 is not None, "index not built/loaded"
        allowed = {cid for cid, c in self.chunks.items() if c.drug_generic in drugs} if drugs else None
        return self.bm25.search(query, top_k=top_k, allowed_ids=allowed)

    def search_with(
        self,
        dense_query: str | Sequence[str],
        sparse_query: str,
        top_k: int = 8,
        drugs: list[str] | None = None,
        sections: list[str] | None = None,
        candidates: int = CANDIDATES,
        extra_boost: Callable[[Chunk], float] | None = None,
    ) -> list[SearchResult]:
        """RRF fusion of dense + BM25. `drugs` is a hard metadata filter; `sections` and `extra_boost` re-weight.

        Several dense queries (e.g. an Arabic question and its English translation) each add their own ranking.
        """
        dense_queries = [dense_query] if isinstance(dense_query, str) else [q for q in dense_query if q]
        d_ranks = [{cid: r for r, (cid, _) in enumerate(self.dense_search(q, top_k=candidates, drugs=drugs), 1)}
                   for q in dense_queries]
        sparse = self.sparse_search(sparse_query, top_k=candidates, drugs=drugs)
        s_rank = {cid: r for r, (cid, _) in enumerate(sparse, 1)}
        rankings = [*d_ranks, s_rank]
        boost_sections = set(sections or [])

        fused: dict[str, float] = {}
        for cid in set().union(*rankings):
            chunk = self.chunks[cid]
            if drugs and chunk.drug_generic not in drugs:  # defence in depth: never leak other drugs
                continue
            score = sum(1.0 / (RRF_K + r[cid]) for r in rankings if cid in r)
            if chunk.section in boost_sections:
                score *= SECTION_BOOST
            if extra_boost is not None:
                score *= extra_boost(chunk)
            fused[cid] = score

        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [SearchResult(self.chunks[cid], s, min((d[cid] for d in d_ranks if cid in d), default=None),
                             s_rank.get(cid)) for cid, s in best]

    def search(
        self,
        query: str,
        top_k: int = 8,
        drugs: list[str] | None = None,
        sections: list[str] | None = None,
        use_query_analysis: bool = True,
    ) -> list[SearchResult]:
        """Convenience search: analyzes the query (drug filter + section boost) then runs `search_with`."""
        analysis = self.analyze(query) if use_query_analysis else None
        drug_filter = drugs if drugs is not None else (analysis.drugs if analysis and analysis.drugs else None)
        boost = sections if sections is not None else (analysis.sections if analysis else [])
        return self.search_with(
            dense_query=analysis.dense_query if analysis else query,
            sparse_query=analysis.sparse_query if analysis else query,
            top_k=top_k, drugs=drug_filter, sections=boost,
        )
