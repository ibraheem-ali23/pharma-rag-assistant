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
    QUICK_TESTS, UPLOAD_TYPES, answer_html, audio_fingerprint, badges_row_html, citation_card_html, direction_for,
    error_card_html, upload_mime,
)
from frontend.styles import CSS  # noqa: E402
from src.config import get_settings  # noqa: E402

st.set_page_config(page_title="PharmaLens · Drug Leaflet Assistant", page_icon="💊", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/medication:"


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


def _error_message(exc: APIError, retry_query: str | None, heard: str | None = None) -> dict[str, Any]:
    quota = isinstance(exc, QuotaExceededError)
    if quota:
        st.session_state.quota_hit = True
    return {"role": "assistant", "kind": "quota" if quota else "error", "content": exc.message,
            "content_ar": exc.message_ar, "heard": heard, "retry_query": None if quota else retry_query}


def _user_bubble(text: str, key: str, language: str | None = None, voice: bool = False) -> None:
    with st.container(key=f"row-user-{key}"):
        with st.chat_message("user", avatar=USER_AVATAR):
            with st.container(key=f"msg-{direction_for(text, language)}-{key}"):
                st.markdown((":material/mic: " if voice else "") + text)


def run_text_query(query: str) -> None:
    ss = st.session_state
    ss.messages.append({"role": "user", "content": query, "language": None})
    _user_bubble(query, "live")
    with st.spinner("Searching the leaflets… · جارٍ البحث في النشرات…"):
        try:
            ss.messages.append(_assistant_message(get_api().chat(query, ss.session_id, ss.tts_enabled), False))
            ss.quota_hit = False
        except APIError as exc:
            ss.messages.append(_error_message(exc, retry_query=query))
    st.rerun()


def run_voice_query(audio: bytes, mime: str) -> None:
    ss = st.session_state
    ext = {"audio/wav": "wav", "audio/webm": "webm", "audio/ogg": "ogg", "audio/mpeg": "mp3"}.get(mime, "wav")
    with st.spinner("Listening and answering… · جارٍ الاستماع والإجابة…"):
        try:
            resp = get_api().voice_chat(audio, ss.session_id, f"question.{ext}", mime, ss.tts_enabled)
            ss.messages.append({"role": "user", "content": resp.transcript, "language": resp.transcript_language,
                                "voice": True})
            ss.messages.append(_assistant_message(resp, True))
            ss.quota_hit = False
        except APIError as exc:
            # the backend returns the transcript when only the answer step failed: retry it as text, no re-recording
            ss.messages.append({"role": "user", "content": exc.transcript or "Voice question · سؤال صوتي",
                                "language": None, "voice": True})
            ss.messages.append(_error_message(exc, retry_query=exc.transcript, heard=exc.transcript))
    st.rerun()


# ----------------------------------------------------------------------------- rendering: conversation

def render_assistant(msg: dict[str, Any], i: int, is_last: bool) -> None:
    with st.container(key=f"row-assistant-{i}"):
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            if msg["kind"] != "answer":
                st.markdown(error_card_html(msg["kind"], msg["content"], msg["content_ar"], msg.get("heard")),
                            unsafe_allow_html=True)
                if is_last and msg.get("retry_query"):
                    st.button("Retry · إعادة المحاولة", key=f"retry_{i}", icon=":material/refresh:",
                              on_click=queue_query, args=(msg["retry_query"],))
                return

            with st.container(key=f"msg-{direction_for(msg['content'], msg['language'])}-{i}"):
                st.markdown(answer_html(msg["content"]), unsafe_allow_html=True)
                for note in msg["notes"]:
                    st.markdown(f'<div class="pl-note">{html.escape(note)}</div>', unsafe_allow_html=True)
            st.markdown(badges_row_html(msg["intent"], msg["language"], msg["latency_ms"], msg["drugs"],
                                        msg["voice"]), unsafe_allow_html=True)
            if msg.get("audio"):
                st.audio(msg["audio"], format="audio/mpeg", autoplay=msg.get("fresh", False))
                msg["fresh"] = False  # autoplay only once, never again on later reruns
            if msg["citations"]:
                with st.expander(f"Sources & Citations · المصادر ({len(msg['citations'])})",
                                 icon=":material/menu_book:"):
                    cards = "".join(citation_card_html(CitationOut(**c)) for c in msg["citations"])
                    st.markdown(cards, unsafe_allow_html=True)
            if msg["disclaimer"]:
                st.markdown(f'<div class="pl-disclaimer" dir="{direction_for(msg["disclaimer"])}">'
                            f'{html.escape(msg["disclaimer"])}</div>', unsafe_allow_html=True)


def render_topbar(health: HealthResponse | None) -> None:
    if health:
        stats = (f'<span class="pl-stat online">Online</span>'
                 f'<span class="pl-stat"><b>{health.drugs_indexed:,}</b> drugs</span>'
                 f'<span class="pl-stat"><b>{health.total_chunks:,}</b> chunks</span>'
                 f'<span class="pl-stat">{html.escape(health.model)}</span>')
    else:
        stats = '<span class="pl-stat offline">Backend offline</span>'
    st.markdown(
        '<div class="pl-topbar"><div class="pl-brand"><div class="pl-logo">Rx</div><div>'
        '<div class="pl-brand-name">PharmaLens</div>'
        '<div class="pl-brand-sub">Drug Leaflet Intelligence Assistant · <span class="ar">مساعد نشرات الأدوية</span>'
        f'</div></div></div><div class="pl-stats">{stats}</div></div>',
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown(
        '<div class="pl-welcome"><h2>Ask about any medicine</h2>'
        "<p>Dose, side effects, interactions, pregnancy and storage — answered from official leaflets.</p>"
        '<p class="ar" dir="rtl">اسأل عن أي دواء بالعربية أو الإنجليزية، كتابةً أو بالصوت.</p></div>'
        '<div class="pl-features">'
        '<div class="pl-feature"><div class="pl-feature-i">✓</div><div class="pl-feature-t">Grounded & cited</div>'
        '<div class="pl-feature-d">Every answer links to the exact openFDA or uploaded leaflet section.</div></div>'
        '<div class="pl-feature"><div class="pl-feature-i">ع</div><div class="pl-feature-t">Arabic & English</div>'
        '<div class="pl-feature-d">Egyptian brand names, colloquial Arabic, voice in and spoken replies.</div></div>'
        '<div class="pl-feature"><div class="pl-feature-i">!</div><div class="pl-feature-t">Safety first</div>'
        '<div class="pl-feature-d">No diagnosis or prescribing — symptom questions are redirected safely.</div></div>'
        '</div><div class="pl-section-label">Try a question</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for n, test in enumerate(QUICK_TESTS):
        cols[n % 2].button(test.query, key=f"suggest_{n}", icon=f":material/{test.icon}:", help=test.label,
                           on_click=queue_query, args=(test.query,), width="stretch")


def render_composer() -> Any:
    with st.container(key="composer"):
        voice_col, toggle_col = st.columns([3, 2], vertical_alignment="center")
        with voice_col:
            recording = st.audio_input("Ask by Voice / اسأل بالصوت", key="voice_input")
        with toggle_col:
            st.toggle("Auto-Play Voice Reply (TTS)", key="tts_enabled",
                      help="Speak each answer aloud (Arabic: Salma, English: Aria).")
    return recording


# ----------------------------------------------------------------------------- rendering: sidebar

def render_upload_card(res: dict[str, Any]) -> None:
    up = UploadResponse(**res)
    name, key = html.escape(up.display_name), html.escape(up.drug_generic)
    if up.duplicate_skipped:
        body = (f"<b>Already indexed</b> · {name} (<code>{key}</code>)<br>"
                "<span class='meta'>Duplicate skipped — no new chunks.</span>")
    else:
        sections = ", ".join(s.replace("_", " ") for s in up.sections_extracted)
        body = (f"<b>Indexed {name}</b> (<code>{key}</code>){' · new drug' if up.is_new_drug else ''}<br>"
                f"<b>{len(up.sections_extracted)}</b>/8 sections · <b>{up.chunks_added}</b> chunks added<br>"
                f"<span class='meta'>{html.escape(sections)}</span><br>"
                f"<span class='meta'>{html.escape(up.method)} · {up.pages_total} page(s) · {up.seconds:.1f}s</span>")
    st.markdown(f'<div class="pl-upload-card{" dup" if up.duplicate_skipped else ""}">{body}</div>',
                unsafe_allow_html=True)


def render_sidebar(health: HealthResponse | None) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown('<div class="pl-side-brand"><div class="pl-logo">Rx</div><b>PharmaLens</b></div>',
                    unsafe_allow_html=True)
        st.button("Clear chat · مسح المحادثة", on_click=clear_chat, icon=":material/delete_sweep:", width="stretch")

        st.markdown('<div class="pl-section-label">Viva demo scenarios</div>', unsafe_allow_html=True)
        for n, test in enumerate(QUICK_TESTS):
            st.button(test.label, key=f"quick_{n}", icon=f":material/{test.icon}:", help=test.query,
                      on_click=queue_query, args=(test.query,), width="stretch")

        st.markdown('<div class="pl-section-label">Upload new drug leaflet</div>', unsafe_allow_html=True)
        with st.form("upload_form", clear_on_submit=True, border=False):
            file = st.file_uploader("Leaflet (PDF / photo)", type=list(UPLOAD_TYPES), label_visibility="collapsed",
                                    help="PDF text is parsed directly; scans and photos are read with Gemini Vision.")
            drug_name = st.text_input("Drug name (optional)", placeholder="Drug name (optional) · اسم الدواء",
                                      label_visibility="collapsed")
            submitted = st.form_submit_button("Index leaflet", type="primary", icon=":material/upload_file:",
                                              width="stretch")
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

        st.markdown('<div class="pl-section-label">Knowledge base</div>', unsafe_allow_html=True)
        if health:
            uploads = health.source_types.get("user_upload", 0)
            st.markdown(
                f'<div class="pl-kb"><div class="pl-kb-tile"><div class="pl-kb-num">{health.drugs_indexed:,}</div>'
                f'<div class="pl-kb-lbl">Drugs</div></div><div class="pl-kb-tile"><div class="pl-kb-num">'
                f'{health.total_chunks:,}</div><div class="pl-kb-lbl">Chunks</div></div></div>'
                f'<div class="pl-kb-meta">openFDA {health.source_types.get("openFDA", 0):,} · uploaded {uploads:,} · '
                f'{html.escape(health.model)}</div>', unsafe_allow_html=True)
        search = st.text_input("Search drugs", placeholder="Search: Panadol, بروفين, metformin…",
                               label_visibility="collapsed")
        drugs = fetch_drugs(get_settings().api_url, search.strip())
        if drugs:
            rows = [{
                "Drug": d["display_name"],
                "Brands": ", ".join(d["brand_names_en"][:3]),
                "عربي": "، ".join(d["brand_names_ar"][:2]),
                "Source": "Uploaded" if d["source_type"] == "user_upload" else
                          ("openFDA+" if d["has_uploads"] else "openFDA"),
            } for d in drugs]
            st.dataframe(rows, hide_index=True, width="stretch", height=240)
            st.caption(f"{len(drugs)} drug(s)")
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
    render_topbar(health)

    if health is None:
        st.error(f"The PharmaLens backend is not reachable at {get_settings().api_url}. Start it with run.bat "
                 "(Windows) or ./run.sh, then reload this page.", icon=":material/power_off:")
        if st.button("Retry connection", icon=":material/refresh:"):
            refresh_knowledge_base()
            st.rerun()
        return

    if ss.quota_hit:
        st.markdown('<div class="pl-banner"><b>Daily AI quota reached.</b> New answers, voice transcription and photo '
                    "OCR are paused until the free Gemini quota resets; safety checks, the drug list and PDF-text "
                    'uploads still work. <span dir="rtl">تم الوصول إلى الحد اليومي — يُرجى المحاولة لاحقًا.</span></div>',
                    unsafe_allow_html=True)

    if not ss.messages:
        render_welcome()
    last = len(ss.messages) - 1
    for i, msg in enumerate(ss.messages):
        if msg["role"] == "user":
            _user_bubble(msg["content"], str(i), msg.get("language"), msg.get("voice", False))
        else:
            render_assistant(msg, i, i == last)

    recording = render_composer()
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
