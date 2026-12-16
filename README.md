# PharmaLens — Drug Leaflet Intelligence Assistant

Bilingual (Arabic/English) RAG over official openFDA drug labels — running **entirely on this machine**.

## Fully local AI pipeline

Every AI step runs locally by default; no question, recording or leaflet leaves the computer, and the app keeps
working with Wi-Fi switched off. The one exception is optional: with `ANSWER_TRANSLATOR=online` (the default) an
Arabic question and the short English answer to it are sent to a free online translator (Google Translate, then
MyMemory), so the question can also be searched in English and the answer read in Arabic;
`ANSWER_TRANSLATOR=local` keeps both steps offline (Arabic questions are then searched as written).

| Stage | Local component |
|---|---|
| Answer generation (grounded RAG) | **llama.cpp** `llama-server` (OpenAI-compatible, `127.0.0.1:11434`) running **Qwen2.5-1.5B-Instruct Q4_K_M** GGUF (986 MB), JSON-schema constrained output, temperature 0.1 |
| Leaflet photos & scanned PDFs (OCR) | **Windows built-in OCR** (`Windows.Media.Ocr`, Arabic + English engines merged in reading order; nothing to download) → bilingual section heuristics |
| Embeddings | **FastEmbed** ONNX `paraphrase-multilingual-MiniLM-L12-v2` (no PyTorch) |
| Retrieval | **ChromaDB** (persistent, cosine) + **BM25** (Snowball EN/AR) fused with RRF |
| Speech-to-text | **faster-whisper** `tiny` (~75 MB), int8 on CPU (CTranslate2, no PyTorch), Arabic/English auto-detect |
| Arabic answers | The 1.5B model answers in English (where it is accurate), then only the short answer is translated: Google Translate or MyMemory via **deep-translator** when online, else the **local model with a medical glossary** plus a sanitizer (e.g. "10 أطعمة" → "10 أقراص"); `[S#]` markers never pass through a translator |
| Text-to-speech | edge-tts neural voices when online → gTTS → **offline Windows SAPI voices** (Microsoft Hoda ar-EG, Zira/David en-US) |
| Digital PDFs | **PyMuPDF** text extraction + header heuristics |

Gemini remains available as an optional cloud provider (`LLM_PROVIDER=gemini`, `STT_PROVIDER=gemini`) but is
never called unless selected. A local Ollama server can replace llama.cpp with `LLM_PROVIDER=ollama`
(`OLLAMA_MODEL=qwen2.5:1.5b`). The status chip in the web app's top bar shows the active model, e.g.
`Local: Qwen2.5-1.5B-Instruct-Q4_K_M (llama.cpp)`; hovering it lists the OCR engine, speech-to-text engine and
offline-voice status.

### Lightweight local setup (~1.1 GB of downloads in total)

Everything runs from the project folder; `bin/` and `models/` are git-ignored.

| Download | Size | Goes to |
|---|---|---|
| llama.cpp Windows CPU build ([releases](https://github.com/ggml-org/llama.cpp/releases), `llama-bXXXX-bin-win-cpu-x64.zip`) | 27 MB zip | extract into `bin/llama/` (contains `llama-server.exe`) |
| [`Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF) | 986 MB | `models/` |
| faster-whisper `tiny` | ~75 MB | `.cache/whisper/` (fetched automatically on first use) |

On a slow connection download the model with a resumable `curl` (re-run the same command to continue):

```powershell
curl.exe -L -C - -o models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
```

`run.bat` starts `llama-server` itself (`-m models/… --host 127.0.0.1 --port 11434 -c 4096 --parallel 1`), waits
until the model is loaded and stops it again on exit; its output goes to `llama-server.log`. Leaflet OCR uses the
OCR engine that ships with Windows 10/11 (Arabic needs the Arabic language pack, which also provides the offline
Arabic voice: *Settings → Time & language → Language & region*). For the offline Arabic voice, `Microsoft Hoda`
must appear under *Settings → Time & language → Speech*.

Model choice was made for the development laptop (Intel i7-7600U, 2 cores / 4 threads, 16 GB RAM, GeForce 930MX
with 2 GB VRAM) on a slow connection: a 1.5B Q4 model is a ~1 GB download and keeps answers usable on a 2-core
CPU; see *Measured latency* below.

## Phase 1: data + hybrid index

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env   # local llama.cpp is the default; GEMINI_API_KEY is optional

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
| `src/rag/engine.py` | Grounded answers with verified `[S#]` citations: normalises the citation spellings small models produce (`[S1, S2]`, `(S1)`, `[S١]`), drops ids that were never provided, strips leaked CJK characters; refusals, 5-turn session memory |
| `src/rag/prompts.py` | System prompt plus a closing per-language instruction (Arabic / English) placed right before the answer, which small local models follow most reliably |
| `src/rag/llm.py` | Provider-neutral interface (`MediaPart`, errors, `create_llm` factory, status label) |
| `src/rag/llamacpp_client.py` | Default local client for `llama-server` over httpx: `/v1/chat/completions`, `json_schema` response format (grammar-constrained), temperature 0.1, retries while the model loads, clear "start PharmaLens with run.bat" errors, token-rate logging |
| `src/rag/llama_server.py` | Launcher helper: reuse a running server or start `llama-server` as a child process, wait for `/health`, explain a missing binary / model file, stop it on exit |
| `src/rag/ollama_client.py` / `ollama_service.py` | Optional Ollama provider (`/api/chat` with a JSON-schema `format`) and its launcher check |
| `src/rag/gemini_client.py` | Optional cloud provider: retries, per-model thinking config, fallback model on quota exhaustion |
| `src/ingestion/windows_ocr.py` + `windows_ocr.ps1` | Local OCR via `Windows.Media.Ocr` (PowerShell bridge): runs the Arabic and English engines, keeps Arabic lines from the Arabic engine (re-ordered right-to-left) and Latin lines from the English one, merged top-to-bottom |
| `src/ingestion/uploader.py` | PDF text / scanned pages / photos → local OCR → 8 sections (heuristics, or one text-only model call when no headings are found) → incremental index append; Gemini Vision only as an optional fallback with `LLM_PROVIDER=gemini` |

With `LLM_PROVIDER=gemini`, `GEMINI_MODEL` defaults to `gemini-3.5-flash` and `GEMINI_FALLBACK_MODEL` takes over
when the primary model's quota is exhausted. Tests marked `live` use the real local models (and the network for
edge-tts / gTTS) and skip when the local model server is not running: `pytest -m "not live"` runs fully offline.

## Phase 3: voice, API, web app and one-click launch

```powershell
.\run.bat          # Windows  (./run.sh on Linux / macOS / Git Bash)
```

The launcher activates `.venv`, starts the local model server (`llama-server` on `127.0.0.1:11434`, or checks
Ollama with `LLM_PROVIDER=ollama`; a missing binary or model file is named, and the app still starts), starts one server
(`uvicorn backend.main:app` on `127.0.0.1:8000`), waits for `/health` and opens the web app at
`http://127.0.0.1:8000` in the default browser. The answer and speech models are warmed up in the background
right after startup. Ctrl+C stops the server. `python scripts/launch.py --no-browser` skips opening the browser;
`--skip-llm` leaves the model server alone.

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, indexed drugs, total chunks, provider, `model_label` (e.g. `Local: Qwen2.5-1.5B-Instruct-Q4_K_M (llama.cpp)`), OCR engine, whether the model server is reachable, speech-to-text engine, offline-voice availability |
| `GET /drugs?q=` | indexed drugs with English/Arabic brand names and source (`openFDA` / `user_upload`), searchable |
| `POST /chat` | `{query, session_id, include_audio}` → answer, citations, detected drugs, intent, language, latency, optional MP3 |
| `POST /voice-chat` | multipart audio (WAV/MP3/WEBM/OGG) → local faster-whisper transcript → RAG → spoken reply (transcript kept if the answer fails) |
| `POST /tts` | `{text, language?}` → `audio/mpeg` (edge-tts / gTTS) or `audio/wav` (offline voice) for any answer (the web app's *Listen* button) |
| `POST /upload-leaflet` | PDF / JPG / PNG / WEBP (+ optional `drug_name`) → incremental indexing, duplicates skipped |

Spoken replies arrive as base64 in `audio_mp3_b64` with their type in `audio_mime` (`audio/mpeg`, or `audio/wav`
from the offline voice) and the engine in `tts_engine` (`edge-tts`, `gtts`, `windows-sapi`).

Errors are JSON `{error, message, message_ar}`: `503 llm_unavailable` (e.g. the model server is not running) /
`tts_unavailable`, `429 quota_exhausted` (Gemini provider only), `400 bad_audio / bad_upload`,
`415 unsupported_media_type` — never a traceback. Recordings that are empty, shorter than 0.6 s or silent are
rejected before speech recognition runs.

| Module | Purpose |
|---|---|
| `src/voice/audio_handler.py` | Validation (size, format, WAV duration/silence) → pluggable transcriber → transcript cleanup; TTS chain edge-tts (`ar-EG-SalmaNeural`, `en-US-AriaNeural`, hard deadline) → gTTS → offline SAPI voice, skipping the online engines for 60 s after they fail so an offline laptop answers instantly |
| `src/voice/whisper_stt.py` | Local faster-whisper STT: PyAV decoding to 16 kHz mono, VAD, model loaded once (thread-safe), languages other than Arabic/English re-decoded as the likelier of the two |
| `src/voice/sapi_tts.py` | Offline Windows SAPI 5 synthesis (classic + OneCore voices, incl. Arabic Hoda) to WAV on a dedicated COM thread |
| `backend/` | FastAPI app (`main.py`), typed schemas, services loaded once in the lifespan handler |
| `frontend/` | Single-page web app (`index.html`, `styles.css`, `app.js`) served by FastAPI at `/`: light & dark themes, per-message RTL/LTR, citation pills and source cards, click- or hold-to-talk recording encoded in the browser as 16 kHz mono PCM WAV, auto-play / Listen voice replies, drag-and-drop leaflet upload with progress, knowledge-base search |
| `scripts/launch.py` | Starts (and on exit stops) `llama-server`, starts the single server, waits for `/health`, opens the browser (used by `run.bat` / `run.sh`) |

### Measured latency (fully local)

Measured on the development laptop (i7-7600U, 2 cores / 4 threads, CPU only, `LLAMA_THREADS=4`) with the
live end-to-end script: real `llama-server` b13350, Qwen2.5-1.5B-Instruct Q4_K_M (986 MB), faster-whisper `tiny`
int8, Windows SAPI voices, 80 drugs / 4,783 chunks indexed.

| Step | Time |
|---|---|
| `llama-server` start + model load | 4.9 s |
| Backend start (index, embeddings, whisper load) | 5.3 s |
| Arabic brand question "ما هي جرعة البنادول للكبار؟" (1,178 prompt tokens, 141 output) | 45.1 s |
| English question "What are the side effects of Augmentin?" (967 prompt tokens, 107 output) | 35.1 s |
| Guardrail "عندي صداع شديد ودوخة آخد دواء إيه؟" (refused before the model is called) | 0.04 s |
| Speech-to-text, 2.7 s English recording / 3.6 s Arabic recording | 1.9 s / 1.9 s |
| Voice question end to end (STT + answer), English | 28.8 s |
| Leaflet photo OCR (Windows OCR, Arabic + English page) | ~1 s |

`llama-bench` on the same CPU: 52.8 tok/s prompt processing and 12.2 tok/s generation with 4 threads (45.8 / 11.5
with 2), so most of an answer's time is reading the five retrieved leaflet chunks. Two safeguards target the small
model and the small speech model: an answer to an Arabic question that comes back without Arabic is regenerated
once in Arabic (llama.cpp reuses the cached prompt, so the retry only re-reads ~50 tokens), and brand names that
whisper `tiny` splits into several words ("كون كور", "الجلوك فاجي", "للبان الدولة") are still matched to the right
drug. Arabic answers from a 1.5B model are understandable but sometimes mix in English terms; `LLM_PROVIDER=ollama`
with a larger model, or `LLM_PROVIDER=gemini`, trades download size or privacy for answer quality.

Leaflet sections: `indications_and_usage`, `dosage_and_administration`, `contraindications`,
`warnings_and_precautions`, `drug_interactions`, `adverse_reactions`, `pregnancy_and_lactation`,
`storage_and_handling`.

> Educational tool — not a substitute for advice from a pharmacist or physician.
