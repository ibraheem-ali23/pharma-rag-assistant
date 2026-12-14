"""PharmaLens — bilingual drug-leaflet assistant (Streamlit UI).

Run the backend first (run.bat / run.sh do both):
    uvicorn backend.main:app --host 127.0.0.1 --port 8000
    streamlit run frontend/app.py --server.port 8501
"""
from __future__ import annotations

import base64
import html
import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` puts only frontend/ on sys.path
    sys.path.insert(0, str(ROOT))

from backend.schemas import ChatResponse, CitationOut, HealthResponse, UploadResponse  # noqa: E402
from frontend.api_client import APIError, PharmaLensAPI, QuotaExceededError  # noqa: E402
from frontend.formatting import (  # noqa: E402
    QUICK_TESTS, UPLOAD_TYPES, audio_fingerprint, badges_row_html, citation_card_html, direction_for, upload_mime,
)
from frontend.styles import CSS  # noqa: E402
from src.config import get_settings  # noqa: E402

st.set_page_config(page_title="PharmaLens · Drug Leaflet Assistant", page_icon="💊", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- state & backend access

@st.cache_resource
def _client_for(api_url: str) -> PharmaLensAPI:
    return PharmaLensAPI(api_url)


def get_api() -> PharmaLensAPI:
    return _client_for(get_settings().api_url)


@st.cache_data(ttl=30, show_spinner=False)
def fetch_health(api_url: str) -> HealthResponse | None:
    try:
        return get_api().health()
    except APIError:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def fetch_drugs(api_url: str, query: str) -> list[dict[str, Any]]:
    try:
        return [d.model_dump() for d in get_api().drugs(query or None).drugs]
    except APIError:
        return []


def init_state() -> None:
    defaults: dict[str, Any] = {
        "session_id": uuid.uuid4().hex,
        "messages": [],
        "last_audio_hash": None,
        "pending_query": None,
        "quota_hit": False,
        "last_upload": None,
        "tts_enabled": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def queue_query(query: str) -> None:
    st.session_state.pending_query = query


def clear_chat() -> None:
    st.session_state.session_id = uuid.uuid4().hex  # the backend keeps memory per session id
    st.session_state.messages = []
    st.session_state.quota_hit = False


def refresh_knowledge_base() -> None:
    fetch_health.clear()
    fetch_drugs.clear()


# ----------------------------------------------------------------------------- chat pipeline

def _assistant_message(resp: ChatResponse, voice: bool) -> dict[str, Any]:
    audio = base64.b64decode(resp.audio_mp3_b64) if resp.audio_mp3_b64 else None
    return {
        "role": "assistant", "kind": "answer", "content": resp.answer, "language": resp.language,
        "intent": resp.intent, "latency_ms": resp.latency_ms, "drugs": resp.detected_drugs, "notes": resp.notes,
        "disclaimer": resp.disclaimer, "citations": [c.model_dump() for c in resp.citations], "voice": voice,
        "audio": audio, "fresh": audio is not None,
    }


def _error_message(exc: APIError) -> dict[str, Any]:
    if isinstance(exc, QuotaExceededError):
        st.session_state.quota_hit = True
    return {"role": "assistant", "kind": "quota" if isinstance(exc, QuotaExceededError) else "error",
            "content": exc.message, "content_ar": exc.message_ar}


def run_text_query(query: str) -> None:
    ss = st.session_state
    ss.messages.append({"role": "user", "content": query, "language": None})
    with st.chat_message("user", avatar="🧑"):
        with st.container(key=f"msg-{direction_for(query)}-live"):
            st.markdown(query)
    with st.spinner("Searching the leaflets… · جارٍ البحث في النشرات…"):
        try:
            ss.messages.append(_assistant_message(get_api().chat(query, ss.session_id, ss.tts_enabled), False))
            ss.quota_hit = False
        except APIError as exc:
            ss.messages.append(_error_message(exc))
    st.rerun()


def run_voice_query(audio: bytes, mime: str) -> None:
    ss = st.session_state
    ext = {"audio/wav": "wav", "audio/webm": "webm", "audio/ogg": "ogg", "audio/mpeg": "mp3"}.get(mime, "wav")
    with st.spinner("Transcribing and answering… · جارٍ التفريغ الصوتي والإجابة…"):
        try:
            resp = get_api().voice_chat(audio, ss.session_id, f"question.{ext}", mime, ss.tts_enabled)
            ss.messages.append({"role": "user", "content": resp.transcript, "language": resp.transcript_language,
                                "voice": True})
            ss.messages.append(_assistant_message(resp, True))
            ss.quota_hit = False
        except APIError as exc:
            ss.messages.append({"role": "user", "content": "🎙️ …", "language": None, "voice": True})
            ss.messages.append(_error_message(exc))
    st.rerun()


# ----------------------------------------------------------------------------- rendering

def render_message(msg: dict[str, Any], i: int) -> None:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            with st.container(key=f"msg-{direction_for(msg['content'], msg.get('language'))}-{i}"):
                st.markdown(("🎙️ " if msg.get("voice") else "") + msg["content"])
        return

    with st.chat_message("assistant", avatar="💊"):
        if msg["kind"] != "answer":
            show = st.warning if msg["kind"] == "quota" else st.error
            show(msg["content"], icon="⏳" if msg["kind"] == "quota" else "⚠️")
            with st.container(key=f"msg-rtl-err-{i}"):
                st.markdown(msg["content_ar"])
            return

        with st.container(key=f"msg-{direction_for(msg['content'], msg['language'])}-{i}"):
            st.markdown(msg["content"])
            for note in msg["notes"]:
                st.info(note, icon="ℹ️")
        st.markdown(badges_row_html(msg["intent"], msg["language"], msg["latency_ms"], msg["drugs"], msg["voice"]),
                    unsafe_allow_html=True)
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/mpeg", autoplay=msg.get("fresh", False))
            msg["fresh"] = False  # autoplay only once, never again on later reruns
        if msg["citations"]:
            title = f"📚 Sources & Citations · المصادر ({len(msg['citations'])})"
            with st.expander(title, expanded=False):
                cards = "".join(citation_card_html(CitationOut(**c)) for c in msg["citations"])
                st.markdown(cards, unsafe_allow_html=True)
        if msg["disclaimer"]:
            st.caption(msg["disclaimer"])


def render_header() -> None:
    st.markdown(
        '<div class="pl-hero"><h1>💊 PharmaLens</h1>'
        '<p>Drug Leaflet Intelligence Assistant · <span class="pl-ar">مساعد نشرات الأدوية الذكي</span></p>'
        '<p style="font-size:.82rem;opacity:.85">Answers grounded in official openFDA leaflets and your uploaded '
        "leaflets, with citations — Arabic & English, text or voice.</p></div>",
        unsafe_allow_html=True,
    )


def render_upload_card(res: dict[str, Any]) -> None:
    up = UploadResponse(**res)
    name, key = html.escape(up.display_name), html.escape(up.drug_generic)
    if up.duplicate_skipped:
        body = (f"<b>Already indexed</b> — {name} (<code>{key}</code>).<br>"
                "Duplicate skipped, no new chunks added.")
    else:
        body = (f"<b>✅ Indexed {name}</b> (<code>{key}</code>)"
                f"{' · new drug' if up.is_new_drug else ''}<br>"
                f"Sections: <b>{len(up.sections_extracted)}</b>/8 · Chunks added: <b>{up.chunks_added}</b><br>"
                f"<span class='pl-status'>{', '.join(s.replace('_', ' ') for s in up.sections_extracted)}</span><br>"
                f"<span class='pl-status'>{up.method} · {up.pages_total} page(s) · {up.seconds:.1f}s</span>")
    st.markdown(f'<div class="pl-upload-card{" dup" if up.duplicate_skipped else ""}">{body}</div>',
                unsafe_allow_html=True)


def render_sidebar(health: HealthResponse | None) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown("### 💊 PharmaLens")
        if health:
            st.markdown(f'<div class="pl-status"><span class="pl-dot"></span>Backend online · model '
                        f'<code>{health.model}</code></div>', unsafe_allow_html=True)
        else:
            st.error("Backend offline", icon="🔌")
        st.button("🧹 Clear chat · مسح المحادثة", on_click=clear_chat, width="stretch")

        st.markdown("#### 🎯 Viva demo quick tests")
        for n, (label, query) in enumerate(QUICK_TESTS):
            st.button(label, key=f"quick_{n}", help=query, on_click=queue_query, args=(query,),
                      width="stretch")

        st.markdown("#### 📤 Upload new drug leaflet")
        with st.form("upload_form", clear_on_submit=True, border=False):
            file = st.file_uploader("Leaflet (PDF / photo)", type=list(UPLOAD_TYPES),
                                    help="PDF text is parsed directly; scans and photos are read with Gemini Vision.")
            drug_name = st.text_input("Drug name (optional)", placeholder="e.g. Duspatalin / دوسباتالين")
            submitted = st.form_submit_button("Index leaflet", type="primary", width="stretch")
        if submitted and file is not None:
            with st.spinner(f"Indexing {file.name}…"):
                try:
                    res = get_api().upload_leaflet(file.getvalue(), file.name, upload_mime(file.name), drug_name)
                    ss.last_upload = res.model_dump()
                    refresh_knowledge_base()
                except APIError as exc:
                    ss.last_upload = None
                    (st.warning if isinstance(exc, QuotaExceededError) else st.error)(exc.message)
        elif submitted:
            st.warning("Choose a PDF or image first.")
        if ss.last_upload:
            render_upload_card(ss.last_upload)

        st.markdown("#### 📚 Knowledge base")
        if health:
            c1, c2 = st.columns(2)
            c1.metric("Drugs", f"{health.drugs_indexed:,}")
            c2.metric("Chunks", f"{health.total_chunks:,}")
            uploads = health.source_types.get("user_upload", 0)
            st.caption(f"openFDA chunks: {health.source_types.get('openFDA', 0):,} · uploaded: {uploads:,}")
        search = st.text_input("Search drugs · ابحث عن دواء", placeholder="Panadol, بروفين, metformin…")
        drugs = fetch_drugs(get_settings().api_url, search.strip())
        if drugs:
            rows = [{
                "Drug": d["display_name"],
                "Brands": ", ".join(d["brand_names_en"][:4]),
                "الأسماء التجارية": "، ".join(d["brand_names_ar"][:3]),
                "Source": "Uploaded Leaflet" if d["source_type"] == "user_upload" else
                          ("openFDA + upload" if d["has_uploads"] else "openFDA"),
            } for d in drugs]
            st.dataframe(rows, hide_index=True, width="stretch", height=260)
            st.caption(f"{len(drugs)} drug(s) shown")
        elif health:
            st.caption("No matching drug.")
        st.markdown('<div class="pl-footer">Educational tool — not a substitute for a pharmacist or physician.<br>'
                    "أداة توعوية — لا تغني عن استشارة الصيدلي أو الطبيب.</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- page

def main() -> None:
    init_state()
    ss = st.session_state
    health = fetch_health(get_settings().api_url)
    render_sidebar(health)
    render_header()

    if health is None:
        st.error(f"The PharmaLens backend is not reachable at {get_settings().api_url}. Start it with run.bat "
                 "(Windows) or ./run.sh, then reload this page.", icon="🔌")
        if st.button("Retry"):
            refresh_knowledge_base()
            st.rerun()
        return

    if ss.quota_hit:
        st.warning("**Daily AI quota reached.** The free Gemini quota for today is used up, so new answers, voice "
                   "transcription and photo OCR are paused. Safety checks, the drug list and PDF-text uploads still "
                   "work.  \n**تم الوصول إلى الحد اليومي للذكاء الاصطناعي** — يُرجى المحاولة لاحقًا.", icon="⏳")

    voice_col, toggle_col = st.columns([3, 2], vertical_alignment="center")
    with voice_col:
        recording = st.audio_input("Ask by Voice / اسأل بالصوت", key="voice_input")
    with toggle_col:
        st.toggle("Auto-Play Voice Reply (TTS)", key="tts_enabled",
                  help="Speak each answer aloud (Arabic: Salma, English: Aria).")

    if not ss.messages:
        st.markdown("##### 👋 Ask about any indexed medicine — dose, side effects, interactions, pregnancy, storage.")
        st.caption("اسأل عن أي دواء: الجرعة، الآثار الجانبية، التداخلات، الحمل، التخزين — أو جرّب أزرار العرض في "
                   "الشريط الجانبي.")
    for i, msg in enumerate(ss.messages):
        render_message(msg, i)

    prompt = st.chat_input("Ask about a medicine… · اسأل عن دواء…")
    if prompt and prompt.strip():
        run_text_query(prompt.strip())
    elif ss.pending_query:
        query, ss.pending_query = ss.pending_query, None
        run_text_query(query)
    elif recording is not None:
        data = recording.getvalue()
        digest = audio_fingerprint(data)
        if data and digest != ss.last_audio_hash:  # reruns keep the widget value: process each recording once
            ss.last_audio_hash = digest
            run_voice_query(data, recording.type or "audio/wav")


main()
