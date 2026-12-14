"""Custom CSS for the PharmaLens Streamlit UI (clean medical-tech look, Arabic RTL support)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Noto+Sans+Arabic:wght@400;600;700&display=swap');

:root {
  --pl-teal: #0f766e;
  --pl-teal-soft: #e6f4f1;
  --pl-ink: #0f172a;
  --pl-muted: #64748b;
  --pl-border: #e2e8f0;
  --pl-violet: #6d28d9;
  --pl-violet-soft: #f1ebfd;
}

html, body, [class*="css"], .stMarkdown, .stChatMessage {
  font-family: 'Inter', 'Noto Sans Arabic', 'Segoe UI', Tahoma, sans-serif;
}

/* ---------- header ---------- */
.pl-hero {
  background: linear-gradient(120deg, #0f766e 0%, #0e7490 55%, #1d4ed8 100%);
  color: #fff; border-radius: 18px; padding: 1.15rem 1.5rem; margin-bottom: 0.9rem;
  box-shadow: 0 10px 30px -12px rgba(14, 116, 144, .55);
}
.pl-hero h1 { color: #fff; font-size: 1.85rem; margin: 0; padding: 0; letter-spacing: -.02em; }
.pl-hero p { margin: .2rem 0 0; opacity: .92; font-size: .95rem; }
.pl-hero .pl-ar { font-family: 'Noto Sans Arabic', Tahoma, sans-serif; direction: rtl; display: inline-block; }

/* ---------- direction-aware chat bubbles ---------- */
[class*="st-key-msg-rtl"] { direction: rtl; text-align: right; font-family: 'Noto Sans Arabic', Tahoma, sans-serif; }
[class*="st-key-msg-rtl"] ul, [class*="st-key-msg-rtl"] ol { padding-right: 1.3rem; padding-left: 0; }
[class*="st-key-msg-ltr"] { direction: ltr; text-align: left; }
.stChatMessage { border-radius: 16px; border: 1px solid var(--pl-border); padding: .75rem 1rem; }
.stChatMessage:has([data-testid="stChatMessageAvatarAssistant"]) { background: #fbfefd; }

/* ---------- badges ---------- */
.pl-badges { display: flex; flex-wrap: wrap; gap: .35rem; margin: .45rem 0 .2rem; direction: ltr; }
.pl-chip {
  font-size: .76rem; padding: .14rem .55rem; border-radius: 999px; background: #f1f5f9; color: #334155;
  border: 1px solid var(--pl-border); white-space: nowrap;
}
.pl-chip.chip-latency { background: var(--pl-teal-soft); color: var(--pl-teal); border-color: #b7e0d8; font-weight: 600; }
.pl-chip.chip-drug { background: #eff6ff; color: #1d4ed8; border-color: #cfe0fb; }
.pl-badge { font-size: .7rem; font-weight: 700; padding: .1rem .5rem; border-radius: 6px; letter-spacing: .02em; }
.badge-fda { background: var(--pl-teal-soft); color: var(--pl-teal); }
.badge-upload { background: var(--pl-violet-soft); color: var(--pl-violet); }

/* ---------- citations ---------- */
.pl-cite { border: 1px solid var(--pl-border); border-radius: 12px; padding: .6rem .8rem; margin-bottom: .55rem; background: #fff; }
.pl-cite-head { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem; font-size: .88rem; direction: ltr; }
.pl-cite-id { background: var(--pl-ink); color: #fff; font-size: .7rem; font-weight: 700; border-radius: 6px; padding: .05rem .4rem; }
.pl-cite-sec { color: var(--pl-muted); }
.pl-cite-text { font-size: .84rem; color: #334155; margin-top: .35rem; line-height: 1.5; }
.pl-cite-file { font-size: .7rem; color: #94a3b8; margin-top: .25rem; direction: ltr; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: #f8fafc; border-right: 1px solid var(--pl-border); }
section[data-testid="stSidebar"] .stButton button { width: 100%; text-align: left; justify-content: flex-start; }
[class*="st-key-quick_"] button p { font-size: .85rem; }
.pl-upload-card {
  border: 1px solid #b7e0d8; background: var(--pl-teal-soft); border-radius: 12px; padding: .65rem .8rem; font-size: .85rem;
}
.pl-upload-card.dup { border-color: #fcd34d; background: #fffbeb; }
.pl-upload-card b { color: var(--pl-ink); }
.pl-status { font-size: .78rem; color: var(--pl-muted); }
.pl-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #10b981; margin-right: .35rem; }
.pl-footer { font-size: .75rem; color: var(--pl-muted); text-align: center; margin-top: 1rem; }
</style>
"""
