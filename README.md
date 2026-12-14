# PharmaLens — Drug Leaflet Intelligence Assistant

Bilingual (Arabic/English) RAG over official openFDA drug labels.

## Phase 1: data + hybrid index

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env   # then fill in GEMINI_API_KEY

.\.venv\Scripts\python scripts\fetch_data.py           # openFDA -> data/leaflets/*.json
.\.venv\Scripts\python scripts\build_brand_mapping.py  # -> data/brand_mapping.json
.\.venv\Scripts\python scripts\build_index.py          # -> data/index/ (Chroma + BM25)
.\.venv\Scripts\python -m pytest
```

## Layout

| Path | Purpose |
|---|---|
| `src/ingestion/` | openFDA client (rate limit, retries, cache), label → 8-section parser, drug & brand catalogs |
| `src/brands.py` | Arabic/English brand + generic resolver (Arabic normalization, ال-prefix stripping, fuzzy) |
| `src/indexing/chunker.py` | Section-aware chunker (sentence packing + overlap, never crosses sections) |
| `src/indexing/embeddings.py` | `fastembed` ONNX multilingual embeddings (no PyTorch) |
| `src/indexing/vector_store.py` | Persistent ChromaDB (cosine) |
| `src/indexing/bm25_store.py` | Persistent BM25 with Snowball EN/AR stemming |
| `src/indexing/hybrid_index.py` | RRF fusion, drug filter from detected brands, section-intent boost |

Leaflet sections: `indications_and_usage`, `dosage_and_administration`, `contraindications`,
`warnings_and_precautions`, `drug_interactions`, `adverse_reactions`, `pregnancy_and_lactation`,
`storage_and_handling`.

> Educational tool — not a substitute for advice from a pharmacist or physician.
