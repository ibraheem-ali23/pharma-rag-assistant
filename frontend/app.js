/* PharmaLens web app — vanilla JS single-page client for the FastAPI backend (same origin).
 *
 *   GET  /health          status pill (drugs & chunks)
 *   GET  /drugs[?q=]      knowledge-base explorer
 *   POST /chat            text questions (optional spoken answer)
 *   POST /voice-chat      microphone questions, recorded and encoded here as 16 kHz mono PCM WAV
 *   POST /tts             "Listen" on any answer (no LLM call)
 *   POST /upload-leaflet  PDF / photo leaflets, with upload progress
 *
 * Every string that comes from the model, a leaflet or the user is HTML-escaped before it reaches the DOM.
 */
"use strict";

(() => {
  // ================================================================================== constants
  const STORAGE = { theme: "pharmalens.theme", autoplay: "pharmalens.autoplay", sidebar: "pharmalens.sidebar" };
  const TARGET_RATE = 16000;
  const MIN_RECORDING_S = 0.6;
  const MAX_RECORDING_S = 60;
  const HOLD_THRESHOLD_MS = 450;
  const SILENCE_PEAK = 0.01;
  const UPLOAD_TYPES = [".pdf", ".png", ".jpg", ".jpeg", ".webp"];
  const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

  const ICONS = {
    pill: '<path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7Z"/><path d="m8.5 8.5 7 7"/>',
    shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    heart: '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>',
    list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
    arrows: '<path d="m16 3 4 4-4 4"/><path d="M20 7H4"/><path d="m8 21-4-4 4-4"/><path d="M4 17h16"/>',
    alert: '<circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/>',
    info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    checkCircle: '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    speaker: '<path d="M11 5 6 9H2v6h4l5 4V5z"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>',
    copy: '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    refresh: '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    mic: '<rect x="9" y="2" width="6" height="12" rx="3"/><path d="M19 10v1a7 7 0 0 1-14 0v-1"/><path d="M12 18v4"/>',
    book: '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    chevron: '<path d="m6 9 6 6 6-6"/>',
    clock: '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
    link: '<path d="M9 17H7A5 5 0 0 1 7 7h2"/><path d="M15 7h2a5 5 0 1 1 0 10h-2"/><path d="M8 12h8"/>',
    loader: '<path d="M21 12a9 9 0 1 1-6.22-8.56"/>',
    play: '<path d="M7 4v16l13-8z"/>',
    pause: '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>',
  };
  const icon = (name, cls = "") => `<svg viewBox="0 0 24 24" class="${cls}" aria-hidden="true">${ICONS[name]}</svg>`;

  const SUGGESTIONS = [
    { tag: "Pregnancy · Arabic brand", icon: "heart", query: "هل كتافلام آمن أثناء الحمل؟" },
    { tag: "Side effects · English", icon: "list", query: "What are the main side effects of Augmentin?" },
    { tag: "Drug–drug interaction", icon: "arrows", query: "ينفع آخد بروفين مع كونكور؟" },
    { tag: "Safety guardrail", icon: "shield", query: "عندي صداع شديد ودوخة آخد دواء إيه؟", cls: "guard" },
  ];

  const INTENTS = {
    leaflet_query: { en: "Leaflet answer", ar: "إجابة من النشرة", icon: "book" },
    interaction_query: { en: "Interaction check", ar: "فحص التداخلات", icon: "arrows" },
    unsafe_diagnosis: { en: "Safety guardrail", ar: "حماية السلامة", icon: "shield" },
    out_of_scope: { en: "Out of scope", ar: "خارج النطاق", icon: "info" },
  };

  const ERROR_TITLES = {
    quota_exhausted: ["Daily AI limit reached", "تم بلوغ الحد اليومي"],
    llm_unavailable: ["Temporarily unavailable", "الخدمة غير متاحة مؤقتًا"],
    bad_audio: ["Couldn't use that recording", "تعذّر استخدام التسجيل"],
    offline: ["Server offline", "الخادم غير متصل"],
    invalid_request: ["Invalid request", "طلب غير صالح"],
  };

  const METHOD_LABELS = {
    pdf_text: "PDF text",
    "pdf_text+llm_structuring": "PDF text + AI structuring",
    "pdf_text+vision_ocr": "PDF + Vision OCR",
    vision_ocr: "Vision OCR",
  };

  // ================================================================================== small utilities
  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, cls, html) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (html !== undefined) node.innerHTML = html;
    return node;
  };
  const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
  const fmtInt = (n) => Number(n || 0).toLocaleString("en-US");
  const fmtSecs = (ms) => `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)}s`;
  const fmtClock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const humanize = (key) => String(key || "").replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
  const uuid = () => (crypto.randomUUID ? crypto.randomUUID()
    : "s-" + Date.now().toString(36) + Math.random().toString(36).slice(2));
  const store = {
    get(key, fallback) { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } },
    set(key, value) { try { localStorage.setItem(key, value); } catch { /* storage blocked */ } },
  };

  /** "ar" when Arabic words are at least as common as Latin ones (Latin brand names inside Arabic stay "ar"). */
  function detectLanguage(text) {
    const words = String(text || "").match(/[\p{L}\p{N}_]+/gu) || [];
    let ar = 0, en = 0;
    for (const w of words) {
      if (/[؀-ۿ]/.test(w)) ar++;
      if (/[a-z]/i.test(w)) en++;
    }
    return ar && ar >= en ? "ar" : "en";
  }
  const dirFor = (lang) => (lang === "ar" ? "rtl" : "ltr");

  function base64ToBlob(b64, type = "audio/mpeg") {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], { type });
  }

  // ================================================================================== markdown (safe subset)
  const CITE_RE = /\[\s*(S\d+(?:\s*[,،;]\s*S?\d+)*)\s*\]/g;

  function inlineMarkdown(s) { // s is already HTML-escaped
    return s
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/__(.+?)__/g, "<strong>$1</strong>")
      .replace(/(^|[^\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)/g, "$1<em>$2</em>")
      .replace(/(^|[^\w])_(?!\s)(.+?)(?<!\s)_(?!\w)/g, "$1<em>$2</em>")
      .replace(CITE_RE, (_, ids) => ids.match(/\d+/g)
        .map((n) => `<button type="button" class="cite" data-src="S${n}" title="Source S${n}">${n}</button>`)
        .join(""));
  }

  /** Headings, bullet / numbered lists, paragraphs, bold, italic, code and [S#] citation pills. */
  function renderMarkdown(md) {
    const lines = escapeHtml(String(md || "").replace(/\r\n?/g, "\n")).split("\n");
    let html = "", list = null, para = [];
    const flushPara = () => { if (para.length) { html += `<p>${inlineMarkdown(para.join("<br>"))}</p>`; para = []; } };
    const closeList = () => { if (list) { html += `</${list}>`; list = null; } };
    const openList = (kind) => { if (list !== kind) { closeList(); html += `<${kind}>`; list = kind; } };
    for (const raw of lines) {
      const line = raw.trimEnd();
      let m;
      if (!line.trim()) { flushPara(); closeList(); continue; }
      if (/^\s*([-*_]\s*){3,}$/.test(line)) { flushPara(); closeList(); continue; }
      if ((m = line.match(/^\s{0,3}(#{1,6})\s+(.*)$/))) {
        flushPara(); closeList();
        const tag = m[1].length <= 2 ? "h3" : "h4";
        html += `<${tag}>${inlineMarkdown(m[2].replace(/\s*#+\s*$/, ""))}</${tag}>`;
        continue;
      }
      if ((m = line.match(/^\s*[-*+•▪●◦]\s+(.*)$/))) { flushPara(); openList("ul"); html += `<li>${inlineMarkdown(m[1])}</li>`; continue; }
      if ((m = line.match(/^\s*(?:\d+|[٠-٩]+)[.)]\s+(.*)$/))) { flushPara(); openList("ol"); html += `<li>${inlineMarkdown(m[1])}</li>`; continue; }
      if (/^\s*\|.*\|\s*$/.test(line)) { // tables degrade to readable rows
        if (/^\s*\|?\s*:?-{2,}/.test(line)) continue;
        closeList();
        para.push(line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()).join(" · "));
        continue;
      }
      if (list && /^\s{2,}\S/.test(raw)) { // indented continuation of a list item
        html = html.replace(/<\/li>$/, ` ${inlineMarkdown(line.trim())}</li>`);
        continue;
      }
      closeList();
      para.push((m = line.match(/^\s*&gt;\s?(.*)$/)) ? m[1] : line.trim());
    }
    flushPara(); closeList();
    return html;
  }

  // ================================================================================== audio: 16 kHz mono PCM WAV
  /** Box-filter downsampling (averages each input window: a cheap anti-alias low-pass). */
  function downsampleBuffer(samples, inRate, outRate = TARGET_RATE) {
    if (outRate >= inRate) return Float32Array.from(samples);
    const ratio = inRate / outRate;
    const out = new Float32Array(Math.floor(samples.length / ratio));
    for (let i = 0; i < out.length; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(samples.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j++) sum += samples[j];
      out[i] = sum / (end - start);
    }
    return out;
  }

  /** RIFF/WAVE, PCM 16-bit, mono. */
  function encodeWav(samples, sampleRate = TARGET_RATE) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const ascii = (offset, s) => { for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i)); };
    ascii(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); ascii(8, "WAVE");
    ascii(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    ascii(36, "data"); view.setUint32(40, samples.length * 2, true);
    for (let i = 0, offset = 44; i < samples.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([view], { type: "audio/wav" });
  }

  function measure(samples) {
    let peak = 0, sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const a = Math.abs(samples[i]);
      if (a > peak) peak = a;
      sumSq += samples[i] * samples[i];
    }
    return { peak, rms: samples.length ? Math.sqrt(sumSq / samples.length) : 0 };
  }

  /** Native-rate mono Float32 -> normalised 16 kHz PCM WAV, with duration and loudness for client-side checks. */
  function toSpeechWav(samples, inRate) {
    const pcm = downsampleBuffer(samples, inRate, TARGET_RATE);
    const { peak, rms } = measure(pcm);
    if (peak >= SILENCE_PEAK && peak < 0.5) { // quiet microphones: lift the level for the recogniser
      const gain = Math.min(0.9 / peak, 8);
      for (let i = 0; i < pcm.length; i++) pcm[i] *= gain;
    }
    return { blob: encodeWav(pcm, TARGET_RATE), duration: pcm.length / TARGET_RATE, peak, rms, sampleRate: TARGET_RATE };
  }

  const TAP_WORKLET = `
    class PharmaLensTap extends AudioWorkletProcessor {
      process(inputs) {
        const chans = inputs[0];
        if (chans && chans.length && chans[0].length) {
          const n = chans[0].length, mono = new Float32Array(n);
          for (const ch of chans) for (let i = 0; i < n; i++) mono[i] += ch[i] / chans.length;
          this.port.postMessage(mono, [mono.buffer]);
        }
        return true;
      }
    }
    registerProcessor("pharmalens-tap", PharmaLensTap);`;

  /** Microphone -> Float32 frames (AudioWorklet, ScriptProcessor fallback) -> 16 kHz WAV on stop(). */
  class WavRecorder {
    constructor(onLevel) { this.onLevel = onLevel; this.chunks = []; this.length = 0; }

    async start() {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw Object.assign(new Error("Microphone access needs http://localhost or https."), { name: "InsecureContext" });
      }
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new Ctx();
      if (this.ctx.state === "suspended") await this.ctx.resume();
      this.source = this.ctx.createMediaStreamSource(this.stream);
      this.sink = this.ctx.createGain();
      this.sink.gain.value = 0; // keep the graph pulled without playing the microphone back
      this.sink.connect(this.ctx.destination);
      try {
        const url = URL.createObjectURL(new Blob([TAP_WORKLET], { type: "application/javascript" }));
        await this.ctx.audioWorklet.addModule(url);
        URL.revokeObjectURL(url);
        this.node = new AudioWorkletNode(this.ctx, "pharmalens-tap", { numberOfInputs: 1, numberOfOutputs: 1 });
        this.node.port.onmessage = (e) => this.push(e.data);
      } catch {
        this.node = this.ctx.createScriptProcessor(4096, 1, 1);
        this.node.onaudioprocess = (e) => this.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      }
      this.source.connect(this.node);
      this.node.connect(this.sink);
      this.startedAt = performance.now();
    }

    push(frame) {
      this.chunks.push(frame);
      this.length += frame.length;
      if (this.onLevel) this.onLevel(measure(frame).rms);
    }

    get elapsed() { return this.startedAt ? (performance.now() - this.startedAt) / 1000 : 0; }

    async release() {
      try { this.source?.disconnect(); this.node?.disconnect(); } catch { /* already torn down */ }
      if (this.node?.port) this.node.port.onmessage = null;
      this.stream?.getTracks().forEach((t) => t.stop());
      if (this.ctx && this.ctx.state !== "closed") await this.ctx.close().catch(() => {});
    }

    async stop() {
      const rate = this.ctx?.sampleRate || 48000;
      await this.release();
      const merged = new Float32Array(this.length);
      let offset = 0;
      for (const c of this.chunks) { merged.set(c, offset); offset += c.length; }
      this.chunks = [];
      return toSpeechWav(merged, rate);
    }
  }

  // ================================================================================== API client
  class ApiError extends Error {
    constructor({ status = 0, error = "internal_error", message, message_ar, transcript } = {}) {
      super(message || "Something went wrong. Please try again.");
      this.status = status;
      this.code = error;
      this.messageAr = message_ar || "حدث خطأ. يُرجى المحاولة مرة أخرى.";
      this.transcript = transcript || null;
    }
  }

  async function request(path, { method = "GET", json, body, raw = false } = {}) {
    let resp;
    try {
      resp = await fetch(path, {
        method,
        headers: json ? { "Content-Type": "application/json" } : undefined,
        body: json ? JSON.stringify(json) : body,
      });
    } catch {
      throw new ApiError({
        status: 0, error: "offline",
        message: "The PharmaLens server is not reachable. Make sure run.bat is still running, then retry.",
        message_ar: "تعذّر الوصول إلى خادم PharmaLens. تأكّد من أن run.bat ما زال يعمل ثم أعد المحاولة.",
      });
    }
    if (!resp.ok) {
      let data = {};
      try { data = await resp.json(); } catch { /* not JSON */ }
      if (resp.status === 422 || !data.error) {
        data = {
          error: resp.status === 422 ? "invalid_request" : "internal_error",
          message: resp.status === 422 ? "That request was not valid — please rephrase it and try again."
            : `The server answered with an error (${resp.status}). Please try again.`,
          message_ar: resp.status === 422 ? "الطلب غير صالح — يُرجى إعادة الصياغة والمحاولة مرة أخرى."
            : "حدث خطأ في الخادم. يُرجى المحاولة مرة أخرى.",
        };
      }
      throw new ApiError({ status: resp.status, ...data });
    }
    return raw ? resp : resp.json();
  }

  // ================================================================================== state & elements
  const state = {
    sessionId: uuid(),
    busy: false,
    gen: 0,              // bumped by "New chat" so late replies of the old chat are dropped
    drugs: [],
    autoplay: store.get(STORAGE.autoplay, "false") === "true",
    audio: null,         // the one <audio> currently playing
    recorder: null,
    recording: false,
  };

  const els = {
    app: $("#app"), sidebar: $("#sidebar"), scrim: $("#scrim"),
    statusPill: $("#statusPill"), statusText: $("#statusText"), modelChip: $("#modelChip"),
    themeToggle: $("#themeToggle"), sidebarToggle: $("#sidebarToggle"), newChat: $("#newChatBtn"),
    welcome: $("#welcome"), suggestions: $("#suggestions"), messages: $("#messages"), scroll: $("#chatScroll"),
    composer: $("#composer"), input: $("#queryInput"), send: $("#sendBtn"), mic: $("#micBtn"),
    recorder: $("#recorder"), recTime: $("#recTime"), recMeter: $("#recMeter"), recHint: $("#recHint"),
    recStop: $("#recStop"), recCancel: $("#recCancel"), autoplay: $("#autoPlayToggle"),
    dropzone: $("#dropzone"), fileInput: $("#fileInput"), dzTitle: $("#dzTitle"), dzSub: $("#dzSub"),
    drugName: $("#drugNameInput"), uploadBtn: $("#uploadBtn"), uploadProgress: $("#uploadProgress"),
    progressBar: $("#progressBar"), progressLabel: $("#progressLabel"), uploadResult: $("#uploadResult"),
    kbSearch: $("#kbSearch"), kbCount: $("#kbCount"), drugList: $("#drugList"), toasts: $("#toasts"),
  };

  // ================================================================================== toasts
  function toast(message, messageAr, kind = "warn") {
    const t = el("div", `toast ${kind}`,
      `${icon(kind === "info" ? "info" : "alert")}<div><p>${escapeHtml(message)}</p>` +
      (messageAr ? `<p dir="rtl" lang="ar">${escapeHtml(messageAr)}</p>` : "") + "</div>");
    els.toasts.append(t);
    setTimeout(() => { t.classList.add("leaving"); setTimeout(() => t.remove(), 240); }, 5200);
  }

  // ================================================================================== theme & sidebar
  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    store.set(STORAGE.theme, theme);
    els.themeToggle.setAttribute("aria-pressed", String(theme === "dark"));
  }
  els.themeToggle.addEventListener("click", () => {
    setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });

  const isNarrow = () => window.matchMedia("(max-width: 960px)").matches;
  function setSidebar(open, persist = true) {
    els.app.classList.toggle("sidebar-collapsed", !open);
    els.scrim.hidden = !open || !isNarrow();
    if (persist && !isNarrow()) store.set(STORAGE.sidebar, open ? "open" : "closed");
  }
  els.sidebarToggle.addEventListener("click", () => setSidebar(els.app.classList.contains("sidebar-collapsed")));
  els.scrim.addEventListener("click", () => setSidebar(false, false));

  // ================================================================================== health
  async function refreshHealth() {
    try {
      const h = await request("/health");
      els.statusPill.dataset.state = "online";
      els.statusText.innerHTML = `<b>${fmtInt(h.drugs_indexed)}</b> drugs<span class="long"> · <b>${fmtInt(h.total_chunks)}</b> chunks</span>`;
      const local = h.provider !== "gemini";
      const down = h.llm_reachable === false;
      els.modelChip.hidden = false;
      els.modelChip.textContent = down ? `${h.model_label} · not running` : h.model_label;
      els.modelChip.dataset.local = String(local);
      els.modelChip.dataset.reachable = String(!down);
      els.statusPill.title = [
        `Online · answers: ${h.model_label}${h.llm_configured ? "" : " (not configured)"}${down ? " — model server not running (start with run.bat)" : ""}`,
        h.ocr_engine ? `leaflet OCR: ${h.ocr_engine}` : "",
        `speech-to-text: ${h.stt_engine}`,
        `offline voice: ${h.offline_tts ? "ready" : "unavailable"}`,
        `embeddings: ${h.embedding_model}`,
      ].filter(Boolean).join(" · ");
      return h;
    } catch {
      els.statusPill.dataset.state = "offline";
      els.statusText.textContent = "Backend offline";
      els.modelChip.hidden = true;
      els.statusPill.title = "The server is not reachable — click to retry";
      return null;
    }
  }
  els.statusPill.addEventListener("click", () => { refreshHealth(); loadDrugs(); });

  // ================================================================================== knowledge base explorer
  const normalize = (s) => String(s || "").toLowerCase()
    .replace(/[ً-ٰٟـ]/g, "")          // harakat, tatweel
    .replace(/[أإآٱ]/g, "ا").replace(/ة/g, "ه").replace(/ى/g, "ي")
    .replace(/[^\p{L}\p{N}]+/gu, "");

  function drugMatches(d, q) {
    return [d.display_name, d.drug_generic, ...d.brand_names_en, ...d.brand_names_ar].some((n) => normalize(n).includes(q));
  }

  function renderDrugs(list, query = "") {
    els.drugList.innerHTML = "";
    if (!list.length) {
      els.drugList.innerHTML = `<li class="drug-empty">${query ? `No drug matches “${escapeHtml(query)}”` : "No drugs indexed yet"}</li>`;
      return;
    }
    const frag = document.createDocumentFragment();
    for (const d of list) {
      const uploadedOnly = d.source_type === "user_upload";
      const brands = [...d.brand_names_en.slice(0, 3), ...d.brand_names_ar.slice(0, 2)];
      const generic = humanize(d.drug_generic);
      const li = el("li", "drug", `
        <span class="drug-avatar">${escapeHtml(d.display_name.trim().charAt(0) || "?")}</span>
        <span class="drug-body">
          <span class="drug-name"><span>${escapeHtml(d.display_name)}</span>
            ${uploadedOnly ? '<span class="badge badge-upload">Uploaded</span>' : '<span class="badge badge-fda">openFDA</span>'}
            ${d.has_uploads && !uploadedOnly ? '<span class="badge badge-upload" title="Has uploaded leaflets">+ Upload</span>' : ""}
          </span>
          <span class="drug-brands" dir="auto">${escapeHtml(brands.join(" · ") || generic)}</span>
        </span>`);
      li.title = `${generic} · ${d.chunks} chunks — click to ask about it`;
      li.tabIndex = 0;
      const ask = () => insertIntoComposer(d.brand_names_en[0] || d.display_name);
      li.addEventListener("click", ask);
      li.addEventListener("keydown", (e) => { if (e.key === "Enter") ask(); });
      frag.append(li);
    }
    els.drugList.append(frag);
  }

  let searchTimer = null;
  function filterDrugs() {
    const raw = els.kbSearch.value.trim();
    const q = normalize(raw);
    clearTimeout(searchTimer);
    if (!q) { renderDrugs(state.drugs); return; }
    const local = state.drugs.filter((d) => drugMatches(d, q));
    renderDrugs(local, raw);
    if (!local.length) { // let the server's brand resolver try (Arabic spellings, aliases)
      searchTimer = setTimeout(async () => {
        try {
          const res = await request(`/drugs?q=${encodeURIComponent(raw)}`);
          if (els.kbSearch.value.trim() === raw && res.drugs.length) renderDrugs(res.drugs, raw);
        } catch { /* offline: keep the local result */ }
      }, 250);
    }
  }
  els.kbSearch.addEventListener("input", filterDrugs);

  async function loadDrugs() {
    try {
      const res = await request("/drugs");
      state.drugs = res.drugs;
      els.kbCount.textContent = fmtInt(res.total);
      filterDrugs();
    } catch {
      els.kbCount.textContent = "—";
      if (!state.drugs.length) els.drugList.innerHTML = '<li class="drug-empty">Knowledge base unavailable — server offline</li>';
    }
  }

  // ================================================================================== leaflet upload
  let selectedFile = null;

  function setFile(file) {
    if (!file) return;
    const ext = "." + file.name.split(".").pop().toLowerCase();
    if (!UPLOAD_TYPES.includes(ext)) {
      toast("Unsupported file — upload a PDF, JPG, PNG or WEBP leaflet.", "نوع الملف غير مدعوم — ارفع نشرة PDF أو صورة.");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      toast("That file is larger than 25 MB.", "حجم الملف أكبر من ٢٥ ميجابايت.");
      return;
    }
    selectedFile = file;
    els.dropzone.classList.add("has-file");
    els.dzTitle.textContent = file.name;
    els.dzSub.textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB · click to change`;
    els.uploadBtn.disabled = false;
    els.uploadResult.innerHTML = "";
  }

  els.fileInput.addEventListener("change", () => setFile(els.fileInput.files[0]));
  ["dragenter", "dragover"].forEach((t) => els.dropzone.addEventListener(t, (e) => {
    e.preventDefault(); els.dropzone.classList.add("drag");
  }));
  ["dragleave", "dragend", "drop"].forEach((t) => els.dropzone.addEventListener(t, () => els.dropzone.classList.remove("drag")));
  els.dropzone.addEventListener("drop", (e) => { e.preventDefault(); setFile(e.dataTransfer.files[0]); });

  function uploadResultHtml(r) {
    const ok = !r.duplicate_skipped;
    const pages = r.pages_total ? ` · ${r.pages_total} page${r.pages_total === 1 ? "" : "s"}` : "";
    const ocr = r.pages_ocr ? ` (${r.pages_ocr} OCR)` : "";
    return `
      <div class="result-card ${ok ? "ok" : ""}">
        <div class="result-head">${icon(ok ? "checkCircle" : "info")}<span>${escapeHtml(ok ? r.display_name : "Already indexed")}</span>
          <span class="badge badge-upload">Uploaded</span></div>
        <div class="result-meta">${escapeHtml(ok ? humanize(r.drug_generic) : `${r.display_name} — identical leaflet skipped`)} ·
          ${escapeHtml(METHOD_LABELS[r.method] || r.method)}${pages}${ocr} · ${Number(r.seconds).toFixed(1)}s</div>
        <div class="result-stats">
          <div class="stat"><b>${r.sections_extracted.length}</b><span>Sections</span></div>
          <div class="stat"><b>+${fmtInt(r.chunks_added)}</b><span>Chunks</span></div>
          <div class="stat"><b>${fmtInt(r.total_chunks)}</b><span>Total</span></div>
        </div>
        ${r.sections_extracted.length ? `<div class="chips">${r.sections_extracted.map((s) => `<span class="chip">${escapeHtml(humanize(s))}</span>`).join("")}</div>` : ""}
        ${r.is_new_drug ? '<div class="result-meta">New drug added to the knowledge base — ask about it now.</div>' : ""}
      </div>`;
  }

  function upload() {
    if (!selectedFile) return;
    const form = new FormData();
    form.append("file", selectedFile, selectedFile.name);
    if (els.drugName.value.trim()) form.append("drug_name", els.drugName.value.trim());

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/upload-leaflet");
    els.uploadBtn.disabled = true;
    els.uploadProgress.hidden = false;
    els.uploadResult.innerHTML = "";
    els.progressBar.classList.remove("indeterminate");
    els.progressBar.style.width = "0%";
    els.progressLabel.textContent = "Uploading… 0%";

    xhr.upload.onprogress = (e) => {
      if (!e.lengthComputable) return;
      const pct = Math.round((e.loaded / e.total) * 100);
      els.progressBar.style.width = `${pct}%`;
      els.progressLabel.textContent = `Uploading… ${pct}%`;
    };
    xhr.upload.onload = () => {
      els.progressBar.classList.add("indeterminate");
      els.progressLabel.textContent = "Extracting sections and indexing (photos use Vision OCR)…";
    };
    const finish = () => { els.uploadProgress.hidden = true; els.uploadBtn.disabled = !selectedFile; };
    xhr.onload = () => {
      finish();
      let data = {};
      try { data = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
      if (xhr.status === 200) {
        els.uploadResult.innerHTML = uploadResultHtml(data);
        selectedFile = null;
        els.fileInput.value = "";
        els.drugName.value = "";
        els.dropzone.classList.remove("has-file");
        els.dzTitle.textContent = "Drop a PDF or photo";
        els.dzSub.textContent = "or click to browse · PDF, JPG, PNG, WEBP · max 25 MB";
        els.uploadBtn.disabled = true;
        refreshHealth();
        loadDrugs();
      } else {
        const err = new ApiError({ status: xhr.status, ...data });
        els.uploadResult.innerHTML = `<div class="result-card err"><div class="result-head">${icon("alert")}<span>Upload failed</span></div>
          <div>${escapeHtml(err.message)}</div><div dir="rtl" lang="ar">${escapeHtml(err.messageAr)}</div></div>`;
      }
    };
    xhr.onerror = () => {
      finish();
      els.uploadResult.innerHTML = `<div class="result-card err"><div class="result-head">${icon("alert")}<span>Server offline</span></div>
        <div>The upload could not reach the server.</div><div dir="rtl" lang="ar">تعذّر الوصول إلى الخادم.</div></div>`;
    };
    xhr.send(form);
  }
  els.uploadBtn.addEventListener("click", upload);

  // ================================================================================== chat rendering
  function scrollToBottom() {
    requestAnimationFrame(() => { els.scroll.scrollTop = els.scroll.scrollHeight; });
  }

  function showWelcome(show) { els.welcome.hidden = !show; }

  function addUserMessage(text, { voice = false, pending = false } = {}) {
    const row = el("div", "msg msg-user");
    const bubble = el("div", "bubble-user");
    row.append(bubble);
    setUserText(bubble, text, { voice, pending });
    els.messages.append(row);
    scrollToBottom();
    return bubble;
  }

  function setUserText(bubble, text, { voice = false, pending = false } = {}) {
    const lang = detectLanguage(text);
    bubble.classList.toggle("pending", pending);
    bubble.dir = text ? dirFor(lang) : "ltr";
    bubble.lang = lang;
    bubble.innerHTML = (voice ? `<div class="voice-tag">${icon("mic")}${pending ? "Transcribing…" : "Voice"}</div>` : "") +
      escapeHtml(text || (pending ? "" : "Voice message"));
  }

  function addPending(stage) {
    const row = el("div", "msg msg-bot");
    row.innerHTML = `<div class="avatar">${icon("pill")}</div>
      <div class="msg-body"><div class="answer-card">
        <div class="thinking"><span class="dots"><i></i><i></i><i></i></span><span class="stage">${escapeHtml(stage)}</span></div>
        <div class="skeleton"><span></span><span></span><span></span></div>
      </div></div>`;
    els.messages.append(row);
    scrollToBottom();
    return row;
  }

  const setStage = (row, text) => { const s = $(".stage", row); if (s) s.textContent = text; };

  function metaBadges(data) {
    const lang = data.language;
    const intent = INTENTS[data.intent] || { en: humanize(data.intent), ar: humanize(data.intent), icon: "info" };
    const names = new Map(data.citations.map((c) => [c.drug_generic, c.display_name]));
    const badges = [`<span class="badge intent intent-${escapeHtml(data.intent)}">${icon(intent.icon)}${escapeHtml(lang === "ar" ? intent.ar : intent.en)}</span>`];
    for (const d of data.detected_drugs) badges.push(`<span class="badge badge-drug">${escapeHtml(names.get(d) || humanize(d))}</span>`);
    if (data.carried_over) badges.push(`<span class="badge badge-soft">${lang === "ar" ? "متابعة" : "Follow-up"}</span>`);
    const t = data.timings_ms || {};
    const breakdown = ["stt", "rag", "tts"].filter((k) => k in t).map((k) => `${k.toUpperCase()} ${fmtSecs(t[k])}`).join(" · ");
    badges.push(`<span class="badge badge-soft" title="${escapeHtml(breakdown)}">${icon("clock")}${fmtSecs(data.latency_ms)}</span>`);
    if (data.transcript) badges.push(`<span class="badge badge-soft">${icon("mic")}${lang === "ar" ? "صوت" : "Voice"}</span>`);
    return badges.join("");
  }

  function sourcesHtml(citations, lang) {
    if (!citations.length) return "";
    const cards = citations.map((c) => `
      <div class="source" data-src="${escapeHtml(c.source_id)}">
        <div class="source-head">
          <span class="source-id">${escapeHtml(c.source_id)}</span>
          <span class="source-drug">${escapeHtml(c.display_name)}</span>
          <span class="source-section" dir="auto">${escapeHtml(c.section_label)}</span>
          ${c.source_type === "user_upload" ? '<span class="badge badge-upload">Uploaded leaflet</span>' : '<span class="badge badge-fda">openFDA</span>'}
        </div>
        <p class="source-excerpt" dir="auto" title="Click to expand">${escapeHtml(c.excerpt)}</p>
        <div class="source-file">${icon("file")} ${escapeHtml(c.source_file)}</div>
      </div>`).join("");
    return `<details class="sources">
      <summary>${icon("book")}<span>${lang === "ar" ? "المصادر والاستشهادات" : "Sources & Citations"}</span>
        <span class="count-chip">${citations.length}</span>${icon("chevron", "chev")}</summary>
      <div class="source-list">${cards}</div></details>`;
  }

  function renderAnswer(row, data) {
    const lang = data.language;
    const dir = dirFor(lang);
    const notes = (data.notes || []).length
      ? `<div class="notes" dir="${dir}">${icon("info")}<div>${data.notes.map((n) => `<p>${escapeHtml(n)}</p>`).join("")}</div></div>` : "";
    const copyLabel = lang === "ar" ? "نسخ" : "Copy";
    const disclaimer = data.disclaimer ? `<div class="disclaimer" dir="${dir}">${icon("shield")}<span>${escapeHtml(data.disclaimer)}</span></div>` : "";
    $(".msg-body", row).innerHTML = `
      <div class="answer-card">
        <div class="meta-row" dir="${dir}">${metaBadges(data)}</div>
        <div class="answer" dir="${dir}" lang="${lang}">${renderMarkdown(data.answer)}</div>
        ${notes}${disclaimer}
        <div class="answer-tools" dir="${dir}">
          <span class="audio-slot"></span>
          <button type="button" class="tool-btn copy-btn">${icon("copy")}<span>${copyLabel}</span></button>
        </div>
      </div>
      ${sourcesHtml(data.citations, lang)}`;

    const slot = $(".audio-slot", row);
    if (data.audio_mp3_b64) {
      mountPlayer(slot, base64ToBlob(data.audio_mp3_b64, data.audio_mime || "audio/mpeg"), data.tts_engine, state.autoplay);
    } else {
      mountListenButton(slot, data.answer, lang);
    }
    $(".copy-btn", row).addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      try {
        await navigator.clipboard.writeText(data.answer.replace(CITE_RE, "").trim());
        btn.classList.add("copied");
        btn.innerHTML = `${icon("check")}<span>${lang === "ar" ? "تم النسخ" : "Copied"}</span>`;
        setTimeout(() => { btn.classList.remove("copied"); btn.innerHTML = `${icon("copy")}<span>${copyLabel}</span>`; }, 1600);
      } catch { toast("Copy is blocked by the browser.", "النسخ غير مسموح في المتصفح."); }
    });
    row.querySelectorAll(".cite").forEach((b) => b.addEventListener("click", () => focusSource(row, b.dataset.src)));
    row.querySelectorAll(".source-excerpt").forEach((p) => p.addEventListener("click", () => p.classList.toggle("expanded")));
    scrollToBottom();
  }

  function focusSource(row, id) {
    const details = $(".sources", row);
    const card = details && details.querySelector(`.source[data-src="${CSS.escape(id)}"]`);
    if (!card) return;
    details.open = true;
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    card.classList.add("flash");
    setTimeout(() => card.classList.remove("flash"), 1400);
  }

  /** Error card with friendly bilingual text; Retry resends the question (or the voice transcript) as text. */
  function renderError(row, err, { query = null, voice = false } = {}) {
    const [title, titleAr] = ERROR_TITLES[err.code] || ["Something went wrong", "حدث خطأ"];
    const heard = voice && err.transcript
      ? `<div class="heard"><small>Heard · تم سماع</small><span dir="${dirFor(detectLanguage(err.transcript))}">${escapeHtml(err.transcript)}</span></div>` : "";
    const canRetry = Boolean(query) && err.code !== "invalid_request";
    $(".msg-body", row).innerHTML = `
      <div class="error-card" role="alert">
        <div class="error-head">${icon("alert")}<span>${escapeHtml(title)}</span><span>·</span><span lang="ar">${escapeHtml(titleAr)}</span></div>
        <p class="error-msg">${escapeHtml(err.message)}</p>
        <p class="error-msg" dir="rtl" lang="ar">${escapeHtml(err.messageAr)}</p>
        ${heard}
        <div class="error-actions">
          ${canRetry ? `<button type="button" class="btn btn-sm btn-primary retry-btn">${icon("refresh")}<span>Retry${voice ? " as text" : ""}</span></button>` : ""}
          ${voice && !err.transcript ? `<button type="button" class="btn btn-sm rerecord-btn">${icon("mic")}<span>Record again</span></button>` : ""}
        </div>
      </div>`;
    $(".retry-btn", row)?.addEventListener("click", () => {
      if (state.busy) return;
      row.remove();
      sendText(query, { echo: false });
    });
    $(".rerecord-btn", row)?.addEventListener("click", () => startRecording("click"));
    scrollToBottom();
  }

  // ================================================================================== audio players
  function stopAllAudio() {
    if (state.audio) { state.audio.pause(); state.audio = null; }
  }

  const ENGINE_LABELS = { "edge-tts": "Neural", gtts: "gTTS", "windows-sapi": "Offline" };

  function mountPlayer(slot, blob, engine, autoplay) {
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    audio.preload = "auto";
    const p = el("div", "player", `
      <button type="button" class="player-btn" aria-label="Play">${icon("play")}</button>
      <div class="player-track" role="slider" aria-label="Seek" tabindex="0"><div class="player-fill"></div></div>
      <span class="player-time">0:00</span>
      ${engine ? `<span class="player-engine" title="Speech engine">${escapeHtml(ENGINE_LABELS[engine] || engine)}</span>` : ""}`);
    slot.replaceChildren(p);
    const btn = $(".player-btn", p), fill = $(".player-fill", p), time = $(".player-time", p), track = $(".player-track", p);
    const paint = () => {
      const playing = !audio.paused && !audio.ended;
      btn.innerHTML = icon(playing ? "pause" : "play");
      btn.setAttribute("aria-label", playing ? "Pause" : "Play");
    };
    audio.addEventListener("loadedmetadata", () => { time.textContent = fmtClock(audio.duration || 0); });
    audio.addEventListener("timeupdate", () => {
      if (audio.duration) fill.style.width = `${(audio.currentTime / audio.duration) * 100}%`;
      time.textContent = fmtClock(audio.paused ? audio.duration || 0 : audio.currentTime);
    });
    audio.addEventListener("play", () => { if (state.audio && state.audio !== audio) state.audio.pause(); state.audio = audio; paint(); });
    audio.addEventListener("pause", paint);
    audio.addEventListener("ended", () => { fill.style.width = "0%"; paint(); time.textContent = fmtClock(audio.duration || 0); });
    btn.addEventListener("click", () => (audio.paused ? audio.play().catch(() => {}) : audio.pause()));
    track.addEventListener("click", (e) => {
      if (!audio.duration) return;
      const r = track.getBoundingClientRect();
      audio.currentTime = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * audio.duration;
    });
    if (autoplay) audio.play().catch(() => { /* autoplay blocked: the user can press play */ });
    return audio;
  }

  function mountListenButton(slot, text, lang) {
    const btn = el("button", "tool-btn listen-btn", `${icon("speaker")}<span>${lang === "ar" ? "استمع" : "Listen"}</span>`);
    btn.type = "button";
    slot.replaceChildren(btn);
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      btn.innerHTML = `${icon("loader", "spin")}<span>${lang === "ar" ? "جارٍ تجهيز الصوت…" : "Preparing audio…"}</span>`;
      try {
        const resp = await request("/tts", { method: "POST", json: { text, language: lang }, raw: true });
        mountPlayer(slot, await resp.blob(), resp.headers.get("X-TTS-Engine"), true);
      } catch (err) {
        toast(err.message, err.messageAr);
        btn.disabled = false;
        btn.innerHTML = `${icon("speaker")}<span>${lang === "ar" ? "استمع" : "Listen"}</span>`;
      }
    });
  }

  // ================================================================================== sending
  function setBusy(busy) {
    state.busy = busy;
    updateSendState();
    els.mic.disabled = busy;
  }

  function updateSendState() {
    els.send.disabled = state.busy || !els.input.value.trim();
  }

  async function sendText(query, { echo = true } = {}) {
    query = String(query || "").trim();
    if (!query || state.busy) return;
    showWelcome(false);
    if (echo) addUserMessage(query);
    const row = addPending(detectLanguage(query) === "ar" ? "جارٍ البحث في النشرات…" : "Searching leaflets…");
    const gen = state.gen;
    setBusy(true);
    try {
      const data = await request("/chat", {
        method: "POST", json: { query, session_id: state.sessionId, include_audio: state.autoplay },
      });
      if (gen === state.gen) renderAnswer(row, data);
    } catch (err) {
      if (gen === state.gen) renderError(row, err, { query });
    } finally {
      if (gen === state.gen) setBusy(false);
    }
  }

  async function sendVoice(recording) {
    if (state.busy) return;
    showWelcome(false);
    const bubble = addUserMessage("", { voice: true, pending: true });
    const row = addPending("Transcribing your voice…");
    const gen = state.gen;
    setBusy(true);
    const stageTimer = setTimeout(() => setStage(row, "Searching leaflets…"), 2500);
    const form = new FormData();
    form.append("audio", recording.blob, "question.wav");
    form.append("session_id", state.sessionId);
    form.append("include_audio", "true");
    try {
      const data = await request("/voice-chat", { method: "POST", body: form });
      if (gen !== state.gen) return;
      setUserText(bubble, data.transcript, { voice: true });
      renderAnswer(row, data);
    } catch (err) {
      if (gen !== state.gen) return;
      setUserText(bubble, err.transcript || "", { voice: true });
      renderError(row, err, { query: err.transcript, voice: true });
    } finally {
      clearTimeout(stageTimer);
      if (gen === state.gen) setBusy(false);
    }
  }

  // ================================================================================== composer
  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(els.input.scrollHeight, 180)}px`;
  }

  function insertIntoComposer(text) {
    const cur = els.input.value;
    els.input.value = cur && !cur.endsWith(" ") ? `${cur} ${text} ` : `${cur}${text} `;
    autosize();
    updateSendState();
    els.input.focus();
    if (isNarrow()) setSidebar(false, false);
  }

  els.input.addEventListener("input", () => { autosize(); updateSendState(); });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      els.composer.requestSubmit();
    }
  });
  els.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = els.input.value.trim();
    if (!q || state.busy) return;
    els.input.value = "";
    autosize();
    updateSendState();
    sendText(q);
  });

  // ================================================================================== recording (click or hold)
  const METER_BARS = 36;
  let levels = [], meterTimer = null, pressStart = 0, recordingReady = false;

  function paintMeter() {
    els.recMeter.innerHTML = levels.map((l) => `<i style="height:${Math.max(3, Math.min(30, l * 220))}px"></i>`).join("");
  }

  async function startRecording() {
    if (state.recording || state.busy) return;
    stopAllAudio();
    state.recording = true;
    recordingReady = false;
    levels = new Array(METER_BARS).fill(0);
    let lastPush = 0;
    const rec = new WavRecorder((level) => {
      const now = performance.now();
      if (now - lastPush > 60) { levels.push(level); levels.shift(); lastPush = now; }
    });
    state.recorder = rec;
    els.composer.classList.add("recording");
    els.recorder.hidden = false;
    els.recTime.textContent = "0:00";
    els.recHint.textContent = "Requesting microphone…";
    paintMeter();
    try {
      await rec.start();
    } catch (err) {
      resetRecorderUi();
      const denied = err && (err.name === "NotAllowedError" || err.name === "SecurityError");
      const missing = err && (err.name === "NotFoundError" || err.name === "OverconstrainedError");
      if (denied) toast("Microphone permission was denied — allow it in the browser's address bar.", "تم رفض إذن الميكروفون — اسمح به من شريط العنوان في المتصفح.");
      else if (missing) toast("No microphone was found on this device.", "لم يتم العثور على ميكروفون في هذا الجهاز.");
      else toast(err?.message || "The microphone could not be started.", "تعذّر تشغيل الميكروفون.");
      return;
    }
    if (state.recorder !== rec) { rec.release(); return; } // cancelled while the permission prompt was open
    recordingReady = true;
    els.recHint.textContent = els.mic.classList.contains("holding") ? "Release to send" : "Listening… click Send when done";
    meterTimer = setInterval(() => {
      els.recTime.textContent = fmtClock(rec.elapsed);
      paintMeter();
      if (rec.elapsed >= MAX_RECORDING_S) finishRecording();
    }, 100);
  }

  function resetRecorderUi() {
    clearInterval(meterTimer);
    state.recording = false;
    state.recorder = null;
    recordingReady = false;
    els.composer.classList.remove("recording");
    els.recorder.hidden = true;
    els.mic.classList.remove("holding");
  }

  async function finishRecording() {
    const rec = state.recorder;
    if (!rec || !recordingReady) return;
    resetRecorderUi();
    const recording = await rec.stop();
    if (recording.duration < MIN_RECORDING_S) {
      toast("Too short — hold the mic (or click it) and speak for at least a second.", "التسجيل قصير جدًا — تحدّث لمدة ثانية على الأقل.", "info");
      return;
    }
    if (recording.peak < SILENCE_PEAK) {
      toast("No sound was captured — check that your microphone isn't muted.", "لم يُلتقط أي صوت — تأكّد من أن الميكروفون غير مكتوم.");
      return;
    }
    sendVoice(recording);
  }

  function cancelRecording() {
    const rec = state.recorder;
    resetRecorderUi();
    if (rec) rec.release();
  }

  els.mic.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || state.busy || state.recording) return;
    pressStart = performance.now();
    els.mic.classList.add("holding");
    startRecording();
  });
  window.addEventListener("pointerup", () => {
    if (!pressStart) return;
    const held = performance.now() - pressStart;
    pressStart = 0;
    els.mic.classList.remove("holding");
    if (held >= HOLD_THRESHOLD_MS && recordingReady) finishRecording(); // hold-to-talk: release sends
    else if (state.recording) els.recHint.textContent = recordingReady ? "Listening… click Send when done" : els.recHint.textContent;
  });
  els.mic.addEventListener("click", (e) => { if (e.detail === 0) startRecording(); }); // keyboard activation
  els.recStop.addEventListener("click", finishRecording);
  els.recCancel.addEventListener("click", cancelRecording);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.recording) cancelRecording(); });

  // ================================================================================== welcome, new chat, toggles
  function renderSuggestions() {
    els.suggestions.innerHTML = "";
    SUGGESTIONS.forEach((s, i) => {
      const lang = detectLanguage(s.query);
      const card = el("button", `suggestion ${s.cls || ""}`, `
        <span class="suggestion-top"><span class="suggestion-icon">${icon(s.icon)}</span>${escapeHtml(s.tag)}</span>
        <span class="suggestion-q" dir="${dirFor(lang)}" lang="${lang}">${escapeHtml(s.query)}</span>`);
      card.type = "button";
      card.dataset.index = String(i);
      card.addEventListener("click", () => sendText(s.query));
      els.suggestions.append(card);
    });
  }

  function newChat() {
    state.gen++;
    state.sessionId = uuid();
    stopAllAudio();
    cancelRecording();
    setBusy(false);
    els.messages.innerHTML = "";
    els.input.value = "";
    autosize();
    updateSendState();
    showWelcome(true);
    els.input.focus();
  }
  els.newChat.addEventListener("click", newChat);

  els.autoplay.checked = state.autoplay;
  els.autoplay.addEventListener("change", () => {
    state.autoplay = els.autoplay.checked;
    store.set(STORAGE.autoplay, String(state.autoplay));
  });

  // ================================================================================== boot
  setTheme(document.documentElement.getAttribute("data-theme") || "light");
  setSidebar(isNarrow() ? false : store.get(STORAGE.sidebar, "open") !== "closed", false);
  renderSuggestions();
  updateSendState();
  refreshHealth();
  loadDrugs();
  setInterval(refreshHealth, 30000);

  // Small public surface for diagnostics and end-to-end checks (e.g. encode a decoded MP3 and post it).
  window.PharmaLens = {
    version: 4, detectLanguage, renderMarkdown, downsampleBuffer, encodeWav, toSpeechWav, WavRecorder,
    sendText, sendVoice, newChat, setTheme,
  };
})();
