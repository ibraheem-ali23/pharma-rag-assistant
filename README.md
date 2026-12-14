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

## Phase 2: RAG engine, guardrails, live uploads

```python
from src.rag.engine import PharmaLensEngine
from src.ingestion.uploader import LeafletUploader

engine = PharmaLensEngine()
r = engine.ask("هل يمكن أخذ البروفين مع الكونكور؟", session_id="user-1")
print(r.answer, r.citations, r.intent)          # Arabic answer, cited openFDA sections
engine.ask("هل آمن في الحمل؟", session_id="user-1")   # follow-up resolves to the previous drugs

LeafletUploader(engine.index, llm=engine.llm).ingest_path(Path("leaflet.pdf"))  # or .jpg/.png/.webp
```

| Module | Purpose |
|---|---|
| `src/rag/query_analyzer.py` | Language, drug entities, intent (`leaflet_query`, `interaction_query`, `unsafe_diagnosis`, `out_of_scope`), red-flag symptoms, follow-up carry-over |
| `src/rag/retriever.py` | Hard drug metadata filter, per-drug interaction retrieval with cross-mention boosting, RRF + section reranking |
| `src/rag/engine.py` | Grounded Gemini answers with verified `[S#]` citations, refusals, 5-turn session memory |
| `src/rag/llm.py` | JSON-mode Gemini client: retries, per-model thinking config, automatic fallback model on quota exhaustion |
| `src/ingestion/uploader.py` | PDF text / scanned-page Vision OCR / image OCR → 8 sections → incremental index append |

`GEMINI_MODEL` defaults to `gemini-3.5-flash`; `GEMINI_FALLBACK_MODEL` is used automatically when the primary
model's quota is exhausted (the free tier allows about 20 requests per model per day). Tests marked `live` call
the real API and skip when every configured model is out of quota: `pytest -m "not live"` runs offline.

## Phase 3: voice, API, UI and one-click launch

```powershell
.\run.bat          # Windows  (./run.sh on Linux / macOS / Git Bash)
```

The launcher activates `.venv`, starts `uvicorn backend.main:app` on `127.0.0.1:8000`, waits for `/health`, then
opens the Streamlit UI on `http://localhost:8501`; closing the UI (Ctrl+C) stops the backend.

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, indexed drugs, total chunks, active Gemini model (fallback once the primary is exhausted) |
| `GET /drugs?q=` | indexed drugs with English/Arabic brand names and source (`openFDA` / `user_upload`), searchable |
| `POST /chat` | `{query, session_id, include_audio}` → answer, citations, detected drugs, intent, language, latency, optional MP3 |
| `POST /voice-chat` | multipart audio (WAV/MP3/WEBM/OGG) → transcript → RAG → spoken MP3 reply |
| `POST /upload-leaflet` | PDF / JPG / PNG / WEBP (+ optional `drug_name`) → incremental indexing, duplicates skipped |

Errors are JSON `{error, message, message_ar}`: `429 quota_exhausted` when the Gemini daily quota is used up,
`503 llm_unavailable`, `400 bad_audio / bad_upload`, `415 unsupported_media_type` — never a traceback.

| Module | Purpose |
|---|---|
| `src/voice/audio_handler.py` | STT with Gemini audio input (Egyptian Arabic / MSA / English, never translated); TTS with edge-tts (`ar-EG-SalmaNeural`, `en-US-AriaNeural`) after markdown + citation cleanup; TTS failures return no audio instead of failing the reply |
| `backend/` | FastAPI app (`main.py`), typed schemas, services loaded once in the lifespan handler |
| `frontend/` | Streamlit UI: RTL/LTR bubbles, sources & citations, voice input, TTS auto-play, leaflet upload, demo buttons, knowledge-base explorer |
| `scripts/launch.py` | Backend + UI orchestration used by `run.bat` / `run.sh` |

Leaflet sections: `indications_and_usage`, `dosage_and_administration`, `contraindications`,
`warnings_and_precautions`, `drug_interactions`, `adverse_reactions`, `pregnancy_and_lactation`,
`storage_and_handling`.

> Educational tool — not a substitute for advice from a pharmacist or physician.
