"""Live, incremental ingestion of user-uploaded drug leaflets (PDF or image, Arabic or English).

PDF   -> PyMuPDF text per page (fully local); pages with too little selectable text (scans) are rendered to PNG
         and routed to OCR automatically.
Image -> OCR (JPG / PNG / WEBP).
OCR is local: the OCR engine built into Windows (src/ingestion/windows_ocr.py, Arabic + English, nothing to
download) turns each page into plain text, which then goes through the same structuring as a digital PDF.
Only with LLM_PROVIDER=gemini, and only when local OCR is unavailable or reads nothing, are the page images sent
to Gemini Vision, which returns the structured sections in one call.
Text is organised into the 8 standard leaflet sections (bilingual header heuristics first, the LLM when the
heuristics can't find the structure), chunked with the section-aware chunker (source_type="user_upload")
and APPENDED to the existing vector store + BM25 index. The new drug is registered in the resolver, so it
is queryable immediately; the existing index is never rebuilt.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import pymupdf
from PIL import Image, UnidentifiedImageError

from src.config import UPLOADS_DIR
from src.indexing.hybrid_index import HybridIndex
from src.ingestion.windows_ocr import OcrUnavailableError
from src.models import SECTION_NAMES, Leaflet
from src.rag.llm import ContentPart, LLMClient, accepts_images, image_part
from src.text_utils import clean_leaflet_text, contains_arabic, normalize_for_match

log = logging.getLogger(__name__)

IMAGE_MIME: dict[str, str] = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MIN_PAGE_TEXT_CHARS = 80      # below this a PDF page is treated as scanned
MAX_OCR_PAGES = 12
OCR_DPI = 170
MAX_IMAGE_SIDE = 2048
MIN_HEURISTIC_SECTIONS = 3

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "drug_name": {"type": "string", "description": "product/brand name as printed"},
        "generic_name_en": {"type": "string", "description": "active ingredient (INN) in English, '' if absent"},
        "brand_names": {"type": "array", "items": {"type": "string"}},
        "language": {"type": "string", "enum": ["ar", "en", "mixed"]},
        "sections": {
            "type": "object",
            "properties": {s: {"type": "string"} for s in SECTION_NAMES},
            "required": list(SECTION_NAMES),
        },
    },
    "required": ["drug_name", "generic_name_en", "brand_names", "language", "sections"],
}

EXTRACTION_PROMPT = """You are given a drug package leaflet (patient information leaflet) as page images and/or
extracted text. Extract it into JSON:
- drug_name: the product/brand name as printed. generic_name_en: the active ingredient(s) in English (INN, e.g.
  "paracetamol", "diclofenac potassium"); translate an Arabic ingredient name to its English INN. '' if not stated.
- brand_names: every brand/product name printed (in the scripts they appear in).
- sections: distribute ALL leaflet text into exactly these keys: indications_and_usage, dosage_and_administration,
  contraindications, warnings_and_precautions, drug_interactions, adverse_reactions, pregnancy_and_lactation,
  storage_and_handling. Use "" for a section the leaflet does not contain.
Rules: copy the text FAITHFULLY in its original language (Arabic stays Arabic, English stays English; if the
leaflet is bilingual keep both). Fix OCR line breaks/hyphenation only. Never translate, summarise, or add
information that is not printed. Ignore marketing text, addresses and barcodes."""


class OcrEngine(Protocol):
    """Local OCR: page images -> plain text in reading order."""

    name: str

    def recognize(self, images: list[bytes]) -> str: ...

# Bilingual section header patterns for text PDFs (matched at the start of a line).
_HEADER_PATTERNS: dict[str, str] = {
    "indications_and_usage": r"indications?(?:\s+(?:and|&)\s+usage)?|uses?|what\s+.{0,40}\s+is\s+used\s+for|therapeutic indications"
                             r"|دواعي\s+(?:الاستعمال|الاستخدام)|الاستعمالات|الاستخدامات|دواعى\s+الاستعمال",
    "dosage_and_administration": r"dosage(?:\s+(?:and|&)\s+administration)?|posology|directions|how\s+to\s+(?:take|use)(?:\s+[^:：]{1,40})?"
                                 r"|الجرع(?:ة|ه|ات)(?:\s+وطريقة\s+الاستعمال)?|طريقة\s+(?:الاستعمال|الاستخدام)",
    "contraindications": r"contra-?indications?|do\s+not\s+(?:take|use)|موانع\s+(?:الاستعمال|الاستخدام)",
    "warnings_and_precautions": r"(?:special\s+)?warnings?(?:\s+(?:and|&)\s+precautions?)?|precautions?"
                                r"|تحذيرات|التحذيرات|الاحتياطات|احتياطات|التحذيرات\s+والاحتياطات",
    "drug_interactions": r"(?:drug\s+)?interactions?(?:\s+with\s+other\s+medicines)?|التداخلات(?:\s+الدوائية)?"
                         r"|التفاعلات(?:\s+الدوائية)?",
    "adverse_reactions": r"adverse\s+(?:reactions?|effects?)|side[\s-]+effects?|undesirable\s+effects"
                         r"|ال[آأا]ثار\s+الجانبية|ال[أا]عراض\s+الجانبية",
    "pregnancy_and_lactation": r"pregnancy(?:\s+(?:and|&)\s+(?:lactation|breast-?feeding))?|lactation|breast-?feeding"
                               r"|الحمل(?:\s+والرضاعة)?|الرضاعة",
    "storage_and_handling": r"storage(?:\s+(?:and|&)\s+handling)?|how\s+to\s+store|التخزين|الحفظ|طريقة\s+الحفظ|ظروف\s+التخزين",
}
_HEADER_RES = {
    s: re.compile(rf"^\s*(?:\d+(?:\.\d+)*[.)]?\s*)?(?:{p})\s*[:：\-–]?\s*(?P<rest>.*)$", re.I)
    for s, p in _HEADER_PATTERNS.items()
}


class UploadError(ValueError):
    """The file cannot be indexed. Messages are user-facing (English + Arabic): never raw library errors."""

    def __init__(self, message: str, message_ar: str | None = None) -> None:
        super().__init__(message)
        self.message_ar: str = message_ar or message


@dataclass
class ExtractedLeaflet:
    drug_name: str
    generic_name_en: str
    brand_names: list[str]
    language: str
    sections: dict[str, str]


@dataclass
class UploadResult:
    upload_id: str
    filename: str
    drug_generic: str
    display_name: str
    is_new_drug: bool
    duplicate: bool
    method: str
    pages_total: int
    pages_ocr: int
    sections_found: list[str] = field(default_factory=list)
    chunks_added: int = 0
    total_chunks: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


class LeafletUploader:
    def __init__(self, index: HybridIndex, llm: LLMClient | None = None, uploads_dir: Path = UPLOADS_DIR,
                 ocr: OcrEngine | None = None) -> None:
        self.index = index
        self.llm = llm
        self.ocr = ocr
        self.uploads_dir = uploads_dir
        self.registry_path = uploads_dir / "registry.json"
        (uploads_dir / "leaflets").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ public API
    def ingest_path(self, path: Path, drug_name: str | None = None) -> UploadResult:
        return self.ingest(path.read_bytes(), path.name, drug_name=drug_name)

    def ingest(self, data: bytes, filename: str, drug_name: str | None = None) -> UploadResult:
        """Index one leaflet file. `drug_name` (optional, user-supplied) names the product when the leaflet
        itself does not print it clearly; the extracted name is kept as an extra brand alias."""
        t0 = time.perf_counter()
        if not data:
            raise UploadError("the file is empty", "الملف فارغ")
        if len(data) > MAX_UPLOAD_BYTES:
            raise UploadError(f"file too large ({len(data) / 1e6:.1f} MB > {MAX_UPLOAD_BYTES / 1e6:.0f} MB)",
                              f"الملف كبير جدًا (الحد الأقصى {MAX_UPLOAD_BYTES // 1_000_000} ميجابايت)")
        upload_id = hashlib.sha256(data).hexdigest()[:12]
        if (existing := self._registry_entry("upload_id", upload_id)) is not None:  # identical file bytes
            return self._duplicate(existing, filename, t0)

        ext = Path(filename).suffix.lower()
        if ext == ".pdf" or data[:5] == b"%PDF-":
            extracted, method, pages_total, pages_ocr = self._from_pdf(data, filename)
        elif ext in IMAGE_MIME:
            extracted, method, pages_total, pages_ocr = self._from_image(data, ext, filename), "vision_ocr", 1, 1
        else:
            raise UploadError(f"unsupported file type '{ext}' (use PDF, JPG, PNG or WEBP)",
                              "نوع الملف غير مدعوم (استخدم PDF أو JPG أو PNG أو WEBP)")

        if drug_name and drug_name.strip():
            extracted = apply_name_hint(extracted, drug_name)

        sections = {s: clean_leaflet_text(extracted.sections.get(s, "") or "") for s in SECTION_NAMES}
        found = [s for s in SECTION_NAMES if sections[s]]
        if not found:
            raise UploadError("no leaflet text could be extracted from the file",
                              "تعذّر استخراج نص النشرة من الملف")
        content_id = hashlib.sha256(json.dumps(sections, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
        if (existing := self._registry_entry("content_id", content_id)) is not None:  # same leaflet, new file
            return self._duplicate(existing, filename, t0)

        key, is_new = self._resolve_key(extracted, upload_id)
        display = extracted.drug_name.strip() or extracted.generic_name_en.strip() or key.replace("_", " ").title()
        leaflet = Leaflet(drug_generic=key, display_name=display, category="user_upload", source_type="user_upload",
                          us_brand_names=[], sections=sections)

        names = [n for n in (extracted.drug_name, extracted.generic_name_en, *extracted.brand_names) if n and n.strip()]
        self.index.resolver.register(key, names)  # resolvable before indexing so chunks carry brand names
        new_chunks = self.index.add_leaflet(leaflet, source_file=filename, source_type="user_upload",
                                            id_prefix=f"upload:{upload_id}::")
        self._persist(upload_id, content_id, filename, leaflet, names, method, pages_total, pages_ocr, found,
                      len(new_chunks))
        return UploadResult(upload_id, filename, key, display, is_new, False, method, pages_total, pages_ocr, found,
                            len(new_chunks), len(self.index.chunks), round(time.perf_counter() - t0, 2))

    # ------------------------------------------------------------------ extraction
    def _from_pdf(self, data: bytes, filename: str) -> tuple[ExtractedLeaflet, str, int, int]:
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:  # PyMuPDF raises several error types for corrupt files
            log.warning("cannot open PDF %s: %s", filename, exc)
            raise UploadError("the PDF is damaged or not a real PDF", "ملف PDF تالف أو غير صالح") from exc
        texts: list[str] = []
        scans: list[bytes] = []
        with doc:
            pages_total = doc.page_count
            for page in doc:
                text = page.get_text("text").strip()
                if len(text) >= MIN_PAGE_TEXT_CHARS:
                    texts.append(text)
                elif len(scans) < MAX_OCR_PAGES:
                    scans.append(page.get_pixmap(dpi=OCR_DPI).tobytes("png"))
        full_text = "\n".join(texts)

        if not scans:
            extracted, structured_by_llm = self._structure_text(full_text, filename)
            return extracted, "pdf_text+llm_structuring" if structured_by_llm else "pdf_text", pages_total, 0

        method = "pdf_text+vision_ocr" if texts else "vision_ocr"
        ocr_text = self._local_ocr(scans)
        if ocr_text or not accepts_images(self.llm):  # local OCR -> text, then the digital-PDF structuring
            if not ocr_text and not full_text:
                raise self._unreadable()
            extracted, _ = self._structure_text("\n".join(t for t in (full_text, ocr_text) if t), filename)
            return extracted, method, pages_total, len(scans)
        images = [image_part(png, "image/png") for png in scans]  # optional cloud fallback (LLM_PROVIDER=gemini)
        return self._llm_extract([full_text] if full_text else [], images), method, pages_total, len(scans)

    def _from_image(self, data: bytes, ext: str, filename: str = "") -> ExtractedLeaflet:
        payload, mime = prepare_image(data, IMAGE_MIME[ext])
        ocr_text = self._local_ocr([payload])
        if ocr_text:
            return self._structure_text(ocr_text, filename)[0]
        if accepts_images(self.llm):  # optional cloud fallback (LLM_PROVIDER=gemini)
            return self._llm_extract([], [image_part(payload, mime)])
        raise self._unreadable()

    def _structure_text(self, text: str, filename: str) -> tuple[ExtractedLeaflet, bool]:
        """(sections, structured_by_llm): bilingual header heuristics first, the LLM only when they find too
        little structure."""
        heuristic = structure_text_heuristically(text, filename)
        if len([s for s in heuristic.sections.values() if s]) >= MIN_HEURISTIC_SECTIONS or self.llm is None:
            return heuristic, False
        return self._llm_extract([text], []), True

    def _local_ocr(self, images: list[bytes]) -> str:
        """Plain text of the page images ('' when there is no local OCR or it read nothing)."""
        if self.ocr is None or not images:
            return ""
        try:
            return clean_leaflet_text(strip_ocr_markup(self.ocr.recognize(images)))
        except OcrUnavailableError as exc:
            log.warning("local OCR failed: %s", exc)
            if accepts_images(self.llm):
                return ""  # the cloud fallback will read the images
            raise UploadError("the image could not be read by the local OCR",
                              "تعذّرت قراءة الصورة بأداة التعرّف الضوئي المحلية") from exc

    def _unreadable(self) -> UploadError:
        if self.ocr is None and not accepts_images(self.llm):
            return UploadError("reading images needs OCR: use Windows (built-in OCR) or set LLM_PROVIDER=gemini",
                               "قراءة الصور تتطلب أداة التعرّف الضوئي المضمّنة في Windows أو مزوّد Gemini")
        return UploadError("no readable text was found in the image", "لم يُعثر على نص مقروء في الصورة")

    def _llm_extract(self, texts: list[str], images: list[ContentPart]) -> ExtractedLeaflet:
        if self.llm is None:
            raise UploadError("structuring this leaflet needs the local model: start PharmaLens with run.bat",
                              "تنظيم هذه النشرة يتطلب النموذج المحلي: شغّل PharmaLens باستخدام run.bat")
        parts: list[ContentPart] = ["Leaflet content follows."]
        parts += [f"EXTRACTED PDF TEXT:\n{t}" for t in texts if t.strip()]
        parts += images
        out = self.llm.generate_json(EXTRACTION_PROMPT, parts, EXTRACTION_SCHEMA)
        secs = out.get("sections") or {}
        return ExtractedLeaflet(
            drug_name=str(out.get("drug_name", "")).strip(),
            generic_name_en=str(out.get("generic_name_en", "")).strip(),
            brand_names=[str(b).strip() for b in out.get("brand_names", []) if str(b).strip()],
            language=str(out.get("language", "en")),
            sections={s: str(secs.get(s, "") or "") for s in SECTION_NAMES},
        )

    # ------------------------------------------------------------------ identity & persistence
    def _resolve_key(self, ex: ExtractedLeaflet, upload_id: str) -> tuple[str, bool]:
        """Map the uploaded drug onto an existing generic when possible, else mint a new key."""
        resolver = self.index.resolver
        for name in (ex.generic_name_en, ex.drug_name, *ex.brand_names):
            if not name:
                continue
            mentions = resolver.detect(name)
            if mentions:
                return mentions[0].generic, mentions[0].generic not in self.index.drugs()
        base = ex.generic_name_en or ("" if contains_arabic(ex.drug_name) else ex.drug_name)
        return (generic_key(base) or f"upload_{upload_id[:8]}"), True

    def _registry(self) -> dict[str, Any]:
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text(encoding="utf-8"))
        return {"uploads": []}

    def _registry_entry(self, key: str, value: str) -> dict[str, Any] | None:
        return next((u for u in self._registry()["uploads"] if u.get(key) == value), None)

    def _duplicate(self, existing: dict[str, Any], filename: str, t0: float) -> UploadResult:
        return UploadResult(
            existing["upload_id"], filename, existing["drug_generic"], existing["display_name"], False, True,
            existing["method"], existing.get("pages_total", 1), existing.get("pages_ocr", 0),
            existing.get("sections", []), 0, len(self.index.chunks), round(time.perf_counter() - t0, 2),
        )

    def _persist(self, upload_id: str, content_id: str, filename: str, leaflet: Leaflet, names: list[str],
                 method: str, pages_total: int, pages_ocr: int, sections: list[str], chunks: int) -> None:
        (self.uploads_dir / "leaflets" / f"{upload_id}.json").write_text(
            json.dumps({"upload_id": upload_id, "source_file": filename, "leaflet": leaflet.model_dump()},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        registry = self._registry()
        registry["uploads"].append({
            "upload_id": upload_id, "content_id": content_id, "filename": filename, "drug_generic": leaflet.drug_generic,
            "display_name": leaflet.display_name, "names": names, "method": method, "pages_total": pages_total,
            "pages_ocr": pages_ocr, "sections": sections, "chunks": chunks,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        self.registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------- helpers

def apply_name_hint(extracted: ExtractedLeaflet, drug_name: str) -> ExtractedLeaflet:
    """Make the user-supplied product name authoritative, keeping the extracted one as an alias."""
    hint = drug_name.strip()
    aliases = [n for n in (extracted.drug_name, *extracted.brand_names) if n and n.strip() and n.strip() != hint]
    return replace(extracted, drug_name=hint, brand_names=list(dict.fromkeys([hint, *aliases])))


_OCR_FENCE_RE = re.compile(r"^\s*```[a-zA-Z]*\s*$", re.M)
_OCR_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_OCR_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1")


def strip_ocr_markup(text: str) -> str:
    """Vision models like to answer in markdown; headings must be plain lines for the section heuristics."""
    text = _OCR_FENCE_RE.sub("", text)
    text = _OCR_HEADING_RE.sub("", text)
    return _OCR_BOLD_RE.sub(r"\2", text)


def prepare_image(data: bytes, mime: str) -> tuple[bytes, str]:
    """Validate an image and downscale very large ones (keeps OCR quality, cuts upload size/latency)."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        log.warning("invalid image upload: %s", exc)
        raise UploadError("the image is damaged or not a supported photo (JPG, PNG or WEBP)",
                          "الصورة تالفة أو بصيغة غير مدعومة (JPG أو PNG أو WEBP)") from exc
    if max(img.size) <= MAX_IMAGE_SIDE and len(data) <= 4 * 1024 * 1024:
        return data, mime
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue(), "image/jpeg"


_SALTS = (
    "hydrochloride", "hcl", "phosphate", "sodium", "potassium", "besylate", "maleate", "citrate", "sulfate",
    "sulphate", "fumarate", "calcium", "magnesium", "bromide", "tartrate", "succinate", "mesylate", "acetate",
    "monohydrate", "dihydrate", "trihydrate", "axetil",
)
_STRENGTH_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|g|ml|%|iu|units?)\b.*$", re.I)
_FORM_RE = re.compile(r"\b(?:film[- ]coated|tablets?|caplets?|capsules?|syrup|suspension|injection|cream|gel|"
                      r"drops|sachets?|oral|solution|patient|leaflet|information)\b.*$", re.I)
_TITLE_RE = re.compile(r"^\s*([^()\d]+?)\s*\(([^)]+)\)")


def generic_key(name: str) -> str:
    """'Oseltamivir Phosphate' -> 'oseltamivir' (snake_case, salts/strengths/forms removed)."""
    name = _FORM_RE.sub("", _STRENGTH_RE.sub("", name))
    words = [w for w in re.split(r"[^a-z0-9]+", normalize_for_match(name)) if w and w not in _SALTS]
    return "_".join(words)[:60]


def parse_title(line: str) -> tuple[str, str, list[str]]:
    """'TAMIFLU (oseltamivir phosphate) 75 mg capsules' -> ('Tamiflu', 'oseltamivir phosphate', ['Tamiflu'])."""
    m = _TITLE_RE.match(line)
    if m:
        brand = m.group(1).strip(" -–:").title()
        return brand, m.group(2).strip(), [brand]
    name = _FORM_RE.sub("", _STRENGTH_RE.sub("", line)).strip(" -–:")
    name = name.title() if name.isupper() else name
    return name or line.strip(), "", [name] if name else []


def structure_text_heuristically(text: str, filename: str = "") -> ExtractedLeaflet:
    """Split leaflet text into the 8 sections using bilingual header lines. Text before any header is ignored
    for sectioning but its first line is used as the drug name."""
    sections: dict[str, list[str]] = {s: [] for s in SECTION_NAMES}
    current: str | None = None
    preamble: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        header = _match_header(line)
        if header is not None:
            current, rest = header
            if rest:
                sections[current].append(rest)
        elif current is None:
            preamble.append(line)
        else:
            sections[current].append(line)
    title = preamble[0] if preamble else Path(filename).stem.replace("_", " ")
    drug_name, generic, brands = parse_title(title[:120])
    return ExtractedLeaflet(
        drug_name=drug_name[:80], generic_name_en=generic, brand_names=brands,
        language="ar" if contains_arabic(text) else "en",
        sections={s: "\n".join(v) for s, v in sections.items()},
    )


def _match_header(line: str) -> tuple[str, str] | None:
    if len(line) > 90:
        return None
    for section, rx in _HEADER_RES.items():
        m = rx.match(line)
        if not m:
            continue
        rest = m.group("rest").strip()
        head_len = len(line) - len(rest)
        # A real header is either the whole line or ends with ':' before inline content.
        if not rest or line[:head_len].rstrip().endswith((":", "：")):
            return section, rest
    return None
