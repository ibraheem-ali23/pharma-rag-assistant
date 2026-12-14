"""Custom CSS for the PharmaLens Streamlit UI: clean clinical look, bilingual typography, RTL-aware chat."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Sans+Arabic:wght@400;500;600&display=swap');

:root {
  --pl-brand: #0f766e;
  --pl-brand-2: #0e7490;
  --pl-brand-soft: #ecf7f5;
  --pl-ink: #0f172a;
  --pl-text: #334155;
  --pl-muted: #64748b;
  --pl-faint: #94a3b8;
  --pl-border: #e5e9f0;
  --pl-surface: #ffffff;
  --pl-canvas: #f6f8fb;
  --pl-blue: #1d4ed8;
  --pl-blue-soft: #eef4ff;
  --pl-violet: #6d28d9;
  --pl-violet-soft: #f3eefe;
  --pl-amber: #b45309;
  --pl-amber-soft: #fff7e8;
  --pl-red: #b91c1c;
  --pl-red-soft: #fef2f2;
  --pl-shadow: 0 1px 2px rgba(15, 23, 42, .04), 0 4px 16px -6px rgba(15, 23, 42, .08);
  --pl-radius: 14px;
}

html, body, .stApp, .stMarkdown, button, input, textarea {
  font-family: 'Inter', 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif;
}
.stApp { background: var(--pl-canvas); }

/* ---------- Streamlit chrome ---------- */
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"], footer { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 980px; padding-top: 1.6rem; padding-bottom: 7rem; }
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--pl-canvas) !important; }
[data-testid="stBottomBlockContainer"] { max-width: 980px; }
[data-testid="stChatInput"] { border-radius: 14px; border-color: var(--pl-border); box-shadow: var(--pl-shadow); }

/* ---------- top bar ---------- */
.pl-topbar {
  display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
  background: var(--pl-surface); border: 1px solid var(--pl-border); border-radius: var(--pl-radius);
  padding: .85rem 1.1rem; box-shadow: var(--pl-shadow); margin-bottom: 1rem;
}
.pl-brand { display: flex; align-items: center; gap: .75rem; }
.pl-logo {
  width: 40px; height: 40px; border-radius: 11px; display: grid; place-items: center; color: #fff;
  background: linear-gradient(135deg, var(--pl-brand) 0%, var(--pl-brand-2) 100%); font-weight: 700; font-size: 1.05rem;
  box-shadow: 0 6px 14px -6px rgba(14, 116, 144, .7);
}
.pl-brand-name { font-size: 1.12rem; font-weight: 700; color: var(--pl-ink); letter-spacing: -.01em; line-height: 1.2; }
.pl-brand-sub { font-size: .8rem; color: var(--pl-muted); }
.pl-brand-sub .ar { font-family: 'IBM Plex Sans Arabic', Tahoma, sans-serif; }
.pl-stats { display: flex; gap: .4rem; flex-wrap: wrap; }
.pl-stat {
  font-size: .75rem; color: var(--pl-text); background: var(--pl-canvas); border: 1px solid var(--pl-border);
  border-radius: 999px; padding: .22rem .65rem; white-space: nowrap;
}
.pl-stat b { color: var(--pl-ink); font-weight: 600; }
.pl-stat.online { color: #047857; background: #ecfdf5; border-color: #c7eedc; }
.pl-stat.online::before { content: ''; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
  background: #10b981; margin-right: .4rem; vertical-align: 1px; box-shadow: 0 0 0 3px rgba(16, 185, 129, .18); }
.pl-stat.offline { color: var(--pl-red); background: var(--pl-red-soft); border-color: #fbd5d5; }

/* ---------- welcome ---------- */
.pl-welcome { text-align: center; padding: 1.6rem 1rem .6rem; }
.pl-welcome h2 { font-size: 1.55rem; font-weight: 700; color: var(--pl-ink); margin: 0 0 .3rem; letter-spacing: -.02em; }
.pl-welcome p { color: var(--pl-muted); margin: 0; font-size: .95rem; }
.pl-welcome .ar { font-family: 'IBM Plex Sans Arabic', Tahoma, sans-serif; margin-top: .25rem; }
.pl-features { display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; margin: 1.3rem 0 1rem; }
.pl-feature { background: var(--pl-surface); border: 1px solid var(--pl-border); border-radius: 12px; padding: .85rem .9rem; text-align: left; }
.pl-feature-t { font-weight: 600; color: var(--pl-ink); font-size: .88rem; margin-bottom: .2rem; }
.pl-feature-d { color: var(--pl-muted); font-size: .8rem; line-height: 1.45; }
.pl-feature-i { width: 28px; height: 28px; border-radius: 8px; display: grid; place-items: center; margin-bottom: .5rem;
  background: var(--pl-brand-soft); color: var(--pl-brand); font-size: .95rem; }
.pl-section-label { font-size: .7rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--pl-faint); margin: .3rem 0 .45rem; }
[class*="st-key-suggest_"] button {
  background: var(--pl-surface); border: 1px solid var(--pl-border); border-radius: 12px; min-height: 3.1rem;
  justify-content: flex-start; text-align: left; box-shadow: var(--pl-shadow);
}
[class*="st-key-suggest_"] button:hover { border-color: var(--pl-brand); color: var(--pl-brand); }
[class*="st-key-suggest_"] button p { font-family: 'IBM Plex Sans Arabic', 'Inter', sans-serif; font-size: .88rem; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] { background: transparent; padding: .2rem 0; gap: .7rem; }
[data-testid="stChatMessageContent"] { min-width: 0; }
[class*="st-key-row-user"] [data-testid="stChatMessage"] { flex-direction: row-reverse; }
[class*="st-key-row-user"] [data-testid="stChatMessageContent"] {
  background: linear-gradient(135deg, #0f766e 0%, #0e7490 100%); color: #fff; border-radius: 16px 4px 16px 16px;
  padding: .6rem .95rem; max-width: 78%; margin-left: auto; flex: 0 1 auto; box-shadow: 0 6px 16px -10px rgba(14, 116, 144, .9);
}
[class*="st-key-row-user"] [data-testid="stChatMessageContent"] p { color: #fff; margin: 0; }
[class*="st-key-row-assistant"] [data-testid="stChatMessageContent"] {
  background: var(--pl-surface); border: 1px solid var(--pl-border); border-radius: 4px 16px 16px 16px;
  padding: .85rem 1.1rem .7rem; box-shadow: var(--pl-shadow);
}
[class*="st-key-msg-rtl"] { direction: rtl; text-align: right; font-family: 'IBM Plex Sans Arabic', Tahoma, sans-serif; }
[class*="st-key-msg-rtl"] p, [class*="st-key-msg-rtl"] li { font-family: 'IBM Plex Sans Arabic', Tahoma, sans-serif; line-height: 1.85; }
[class*="st-key-msg-rtl"] ul, [class*="st-key-msg-rtl"] ol { padding-right: 1.3rem; padding-left: 0; }
[class*="st-key-msg-ltr"] { direction: ltr; text-align: left; }
[class*="st-key-row-assistant"] p, [class*="st-key-row-assistant"] li { color: var(--pl-text); font-size: .95rem; line-height: 1.7; }
[class*="st-key-row-assistant"] strong { color: var(--pl-ink); }
.pl-ref {
  display: inline-grid; place-items: center; min-width: 1.15rem; height: 1.15rem; padding: 0 .25rem; margin: 0 .12rem;
  border-radius: 6px; background: var(--pl-brand-soft); color: var(--pl-brand); font-size: .68rem; font-weight: 700;
  vertical-align: .15em; font-family: 'Inter', sans-serif; line-height: 1;
}
.pl-note { font-size: .84rem; color: var(--pl-blue); background: var(--pl-blue-soft); border-radius: 10px; padding: .5rem .75rem; margin: .4rem 0; }

/* ---------- message meta ---------- */
.pl-badges { display: flex; flex-wrap: wrap; gap: .35rem; margin: .55rem 0 .15rem; direction: ltr; }
.pl-chip {
  display: inline-flex; align-items: center; gap: .35rem; font-size: .72rem; font-weight: 500; padding: .16rem .55rem;
  border-radius: 999px; background: var(--pl-canvas); color: var(--pl-text); border: 1px solid var(--pl-border); white-space: nowrap;
}
.pl-chip .pl-dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; display: inline-block; }
.pl-chip.intent-leaflet { color: var(--pl-brand); background: var(--pl-brand-soft); border-color: #cde9e3; }
.pl-chip.intent-interaction { color: var(--pl-blue); background: var(--pl-blue-soft); border-color: #d7e3fd; }
.pl-chip.intent-guardrail { color: var(--pl-amber); background: var(--pl-amber-soft); border-color: #f8e2bb; }
.pl-chip.intent-scope { color: var(--pl-muted); }
.pl-chip.chip-latency { font-variant-numeric: tabular-nums; }
.pl-chip.chip-drug { text-transform: capitalize; }
.pl-disclaimer { font-size: .74rem; color: var(--pl-faint); border-top: 1px dashed var(--pl-border); margin-top: .55rem; padding-top: .45rem; }
[class*="st-key-row-assistant"] [data-testid="stExpander"] details { border: 1px solid var(--pl-border); border-radius: 10px; background: #fbfcfe; }
[class*="st-key-row-assistant"] [data-testid="stExpander"] summary p { font-size: .82rem; font-weight: 600; color: var(--pl-text); }
[class*="st-key-row-assistant"] audio { height: 36px; margin-top: .4rem; }

/* ---------- citations ---------- */
.pl-cite { border: 1px solid var(--pl-border); border-radius: 10px; padding: .6rem .75rem; margin-bottom: .5rem; background: #fff; }
.pl-cite-head { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem; font-size: .84rem; direction: ltr; }
.pl-cite-id { background: var(--pl-brand); color: #fff; font-size: .68rem; font-weight: 700; border-radius: 6px; padding: .05rem .42rem; }
.pl-cite-drug { font-weight: 600; color: var(--pl-ink); }
.pl-cite-sec { color: var(--pl-muted); }
.pl-cite-sec::before { content: '·'; margin-right: .45rem; color: var(--pl-faint); }
.pl-cite-text { font-size: .82rem; color: var(--pl-text); margin-top: .35rem; line-height: 1.55; }
.pl-cite-file { font-size: .68rem; color: var(--pl-faint); margin-top: .25rem; direction: ltr; }
.pl-badge { font-size: .66rem; font-weight: 700; padding: .1rem .45rem; border-radius: 6px; letter-spacing: .02em; margin-left: auto; }
.badge-fda { background: var(--pl-brand-soft); color: var(--pl-brand); }
.badge-upload { background: var(--pl-violet-soft); color: var(--pl-violet); }

/* ---------- errors ---------- */
.pl-err { border-radius: 12px; padding: .75rem .95rem; border: 1px solid; }
.pl-err-error { background: var(--pl-red-soft); border-color: #fbd5d5; }
.pl-err-quota { background: var(--pl-amber-soft); border-color: #f8e2bb; }
.pl-err-title { display: flex; justify-content: space-between; gap: 1rem; font-weight: 600; font-size: .9rem; margin-bottom: .25rem; }
.pl-err-error .pl-err-title { color: var(--pl-red); }
.pl-err-quota .pl-err-title { color: var(--pl-amber); }
.pl-err-msg { font-size: .85rem; color: var(--pl-text); line-height: 1.6; }
.pl-err-msg[dir="rtl"] { font-family: 'IBM Plex Sans Arabic', Tahoma, sans-serif; }
.pl-err-heard { font-size: .8rem; color: var(--pl-muted); margin-top: .4rem; }
.pl-banner { border-radius: 12px; padding: .7rem 1rem; background: var(--pl-amber-soft); border: 1px solid #f8e2bb;
  color: var(--pl-amber); font-size: .86rem; margin-bottom: .8rem; }

/* ---------- voice composer ---------- */
[class*="st-key-composer"] { background: var(--pl-surface); border: 1px solid var(--pl-border); border-radius: var(--pl-radius);
  padding: .6rem .9rem .3rem; box-shadow: var(--pl-shadow); margin-top: .6rem; }
[class*="st-key-composer"] label p { font-size: .8rem; font-weight: 600; color: var(--pl-text); }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: var(--pl-surface); border-right: 1px solid var(--pl-border); }
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1rem; }
section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; text-align: left; border-radius: 10px; }
section[data-testid="stSidebar"] .stButton button > div, [class*="st-key-suggest_"] button > div { justify-content: flex-start; }
section[data-testid="stSidebar"] .stButton button > div > span, [class*="st-key-suggest_"] button > div > span { gap: .55rem; }
[class*="st-key-quick_"] button { background: var(--pl-canvas); border: 1px solid var(--pl-border); }
[class*="st-key-quick_"] button:hover { border-color: var(--pl-brand); color: var(--pl-brand); background: var(--pl-brand-soft); }
[class*="st-key-quick_"] button p { font-size: .84rem; }
.pl-side-brand { display: flex; align-items: center; gap: .6rem; margin-bottom: .2rem; }
.pl-side-brand .pl-logo { width: 32px; height: 32px; border-radius: 9px; font-size: .9rem; }
.pl-side-brand b { font-size: 1rem; color: var(--pl-ink); }
.pl-kb { display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; margin-bottom: .6rem; }
.pl-kb-tile { background: var(--pl-canvas); border: 1px solid var(--pl-border); border-radius: 10px; padding: .55rem .7rem; }
.pl-kb-num { font-size: 1.25rem; font-weight: 700; color: var(--pl-ink); font-variant-numeric: tabular-nums; line-height: 1.2; }
.pl-kb-lbl { font-size: .7rem; color: var(--pl-muted); text-transform: uppercase; letter-spacing: .06em; }
.pl-kb-meta { font-size: .72rem; color: var(--pl-muted); margin: -.2rem 0 .5rem; }
.pl-upload-card { border: 1px solid #cde9e3; background: var(--pl-brand-soft); border-radius: 10px; padding: .65rem .8rem;
  font-size: .82rem; color: var(--pl-text); margin-top: .5rem; }
.pl-upload-card.dup { border-color: #f8e2bb; background: var(--pl-amber-soft); }
.pl-upload-card b { color: var(--pl-ink); }
.pl-upload-card .meta { color: var(--pl-muted); font-size: .74rem; }
.pl-footer { font-size: .72rem; color: var(--pl-faint); text-align: center; margin-top: 1.2rem; line-height: 1.6; }
</style>
"""
