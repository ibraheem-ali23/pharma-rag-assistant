"""Phase 2: live incremental leaflet upload (PDF text, scanned PDF -> Vision OCR, images)."""
from __future__ import annotations

import io
import json

import pymupdf
import pytest
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

from conftest import FakeLLM
from src.brands import BrandResolver
from src.indexing.hybrid_index import HybridIndex
from src.ingestion.uploader import LeafletUploader, UploadError, structure_text_heuristically
from src.models import SECTION_NAMES
from src.rag.engine import PharmaLensEngine
from src.rag.memory import ConversationMemory
from src.text_utils import contains_arabic

TAMIFLU_TEXT = """TAMIFLU (oseltamivir phosphate) 75 mg capsules
1 INDICATIONS AND USAGE
TAMIFLU is indicated for the treatment of acute, uncomplicated influenza A and B in patients 2 weeks of age and
older who have been symptomatic for no more than 48 hours.
2 DOSAGE AND ADMINISTRATION
Treatment of influenza in adults and adolescents 13 years and older: 75 mg orally twice daily for 5 days.
Prophylaxis of influenza: 75 mg orally once daily for at least 10 days following close contact.
Reduce the dose in patients with creatinine clearance between 10 and 30 mL/minute.
CONTRAINDICATIONS
Patients with known serious hypersensitivity to oseltamivir or any component of TAMIFLU.
WARNINGS AND PRECAUTIONS
Serious skin and hypersensitivity reactions such as Stevens-Johnson syndrome have been reported.
Neuropsychiatric events: patients with influenza, including those receiving TAMIFLU, should be monitored for
abnormal behavior.
DRUG INTERACTIONS
Avoid administration of live attenuated influenza vaccine within 2 weeks before or 48 hours after TAMIFLU.
ADVERSE REACTIONS
The most common adverse reactions (>1% and more common than with placebo) are nausea and vomiting.
PREGNANCY AND LACTATION
Available data in pregnant women have not shown an increased risk of major birth defects.
STORAGE AND HANDLING
Store capsules at 25 degrees C; excursions permitted to 15 to 30 degrees C."""

MEBEVERINE_EXTRACTION = {
    "drug_name": "Duspatalin 135 mg",
    "generic_name_en": "mebeverine hydrochloride",
    "brand_names": ["Duspatalin", "دوسباتالين"],
    "language": "ar",
    "sections": {
        "indications_and_usage": "علاج أعراض القولون العصبي وتقلصات الأمعاء.",
        "dosage_and_administration": "قرص واحد ١٣٥ مجم ثلاث مرات يوميًا قبل الوجبات بعشرين دقيقة.",
        "contraindications": "الحساسية لمادة الميبيفرين.",
        "warnings_and_precautions": "",
        "drug_interactions": "",
        "adverse_reactions": "نادرًا: طفح جلدي أو حساسية.",
        "pregnancy_and_lactation": "لا يُنصح باستخدامه أثناء الحمل والرضاعة إلا بعد استشارة الطبيب.",
        "storage_and_handling": "يحفظ في درجة حرارة أقل من ٣٠ درجة مئوية.",
    },
}

PANADOL_AR_EXTRACTION = {
    "drug_name": "بانادول إكسترا",
    "generic_name_en": "paracetamol",
    "brand_names": ["Panadol Extra", "بانادول إكسترا"],
    "language": "ar",
    "sections": {s: "" for s in SECTION_NAMES} | {
        "dosage_and_administration": "البالغون: قرصان كل ٤ إلى ٦ ساعات عند الحاجة، بحد أقصى ٨ أقراص خلال ٢٤ ساعة.",
        "warnings_and_precautions": "لا تتناول مع أدوية أخرى تحتوي على الباراسيتامول.",
    },
}


def text_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    lines = text.splitlines()
    for start in range(0, len(lines), 40):
        page = doc.new_page()
        page.insert_text((40, 50), "\n".join(lines[start:start + 40]), fontsize=9)
    return doc.tobytes()


def render_image(lines: list[str], size: tuple[int, int] = (1100, 900), fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    y = 30
    for line in lines:
        draw.text((30, y), line, fill="black", font=font)
        y += 38
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def scanned_pdf(image_png: bytes) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(page.rect, stream=image_png)
    return doc.tobytes()


@pytest.fixture(scope="module")
def uploads_dir(isolated_index):
    return isolated_index.uploads_dir


def _counts(idx: HybridIndex) -> tuple[int, int, int]:
    return len(idx.chunks), idx.vectors.count(), len(idx.bm25)


# ----------------------------------------------------------------------------- unit: sectioning & validation

def test_heuristic_sectioning_english_and_arabic() -> None:
    en = structure_text_heuristically(TAMIFLU_TEXT)
    assert (en.drug_name, en.generic_name_en, en.brand_names) == ("Tamiflu", "oseltamivir phosphate", ["Tamiflu"])
    assert all(en.sections[s] for s in SECTION_NAMES)
    assert "75 mg orally twice daily" in en.sections["dosage_and_administration"]
    ar = structure_text_heuristically(
        "دوسباتالين\nدواعي الاستعمال:\nالقولون العصبي.\nالجرعة وطريقة الاستعمال\nقرص ثلاث مرات يوميا.\n"
        "التخزين: يحفظ بعيدا عن الحرارة.")
    assert ar.language == "ar"
    assert ar.sections["dosage_and_administration"] == "قرص ثلاث مرات يوميا."
    assert ar.sections["storage_and_handling"] == "يحفظ بعيدا عن الحرارة."


def test_rejects_unsupported_and_corrupt_files(isolated_index, uploads_dir) -> None:
    up = LeafletUploader(isolated_index, llm=FakeLLM(), uploads_dir=uploads_dir)
    with pytest.raises(UploadError):
        up.ingest(b"hello", "notes.txt")
    with pytest.raises(UploadError):
        up.ingest(b"not really a png", "leaflet.png")
    with pytest.raises(UploadError):
        up.ingest(b"", "empty.pdf")


# ----------------------------------------------------------------------------- PDF text path (no LLM needed)

def test_pdf_upload_is_incremental_and_immediately_queryable(isolated_index, uploads_dir) -> None:
    idx = isolated_index
    before = _counts(idx)
    sample_ids = list(idx.chunks)[:: max(1, len(idx.chunks) // 50)]
    sample_text = {cid: idx.chunks[cid].text for cid in sample_ids}

    up = LeafletUploader(idx, llm=None, uploads_dir=uploads_dir)
    res = up.ingest(text_pdf(TAMIFLU_TEXT), "tamiflu_leaflet.pdf")

    assert res.method == "pdf_text" and res.pages_ocr == 0 and not res.duplicate
    assert res.is_new_drug and res.drug_generic == "oseltamivir" and res.display_name == "Tamiflu"
    assert set(res.sections_found) == set(SECTION_NAMES)
    assert res.chunks_added > 0
    after = _counts(idx)
    # exactly the new chunks were appended to all three stores; nothing was rebuilt or dropped
    assert after == tuple(b + res.chunks_added for b in before)
    assert all(idx.chunks[cid].text == t for cid, t in sample_text.items())
    assert res.seconds < 60

    new_chunks = [c for c in idx.chunks.values() if c.source_file == "tamiflu_leaflet.pdf"]
    assert len(new_chunks) == res.chunks_added
    assert all(c.source_type == "user_upload" and c.chunk_id.startswith("upload:") for c in new_chunks)

    # resolvable by brand immediately, and retrieval is filtered to it
    assert idx.resolver.resolve("Tamiflu") == res.drug_generic
    hits = idx.search("What is the Tamiflu dose for adults?", top_k=3)
    assert hits[0].chunk.drug_generic == res.drug_generic
    assert hits[0].chunk.section == "dosage_and_administration"
    assert "75 mg" in hits[0].chunk.text

    # the engine answers from the uploaded leaflet only
    llm = FakeLLM()
    r = PharmaLensEngine(index=idx, llm=llm, memory=ConversationMemory()).ask("What is the Tamiflu dose for adults?")
    assert r.drugs == [res.drug_generic] and r.citations[0].source_type == "user_upload"
    assert "source=user_upload:tamiflu_leaflet.pdf" in llm.last_prompt


def test_upload_persists_across_reload(isolated_index, uploads_dir) -> None:
    registry = json.loads((uploads_dir / "registry.json").read_text(encoding="utf-8"))
    entry = next(u for u in registry["uploads"] if u["filename"] == "tamiflu_leaflet.pdf")
    reloaded_resolver = BrandResolver(registry_path=uploads_dir / "registry.json")
    assert reloaded_resolver.resolve("Tamiflu") == entry["drug_generic"]
    reloaded = HybridIndex.load(isolated_index.index_dir, embedder=isolated_index.embedder, resolver=reloaded_resolver)
    assert _counts(reloaded) == _counts(isolated_index)
    assert reloaded.search("Tamiflu storage temperature", top_k=1)[0].chunk.drug_generic == entry["drug_generic"]
    assert (uploads_dir / "leaflets" / f"{entry['upload_id']}.json").exists()


def test_duplicate_upload_is_not_reindexed(isolated_index, uploads_dir) -> None:
    before = _counts(isolated_index)
    res = LeafletUploader(isolated_index, uploads_dir=uploads_dir).ingest(text_pdf(TAMIFLU_TEXT), "again.pdf")
    assert res.duplicate and res.chunks_added == 0
    assert _counts(isolated_index) == before


# ----------------------------------------------------------------------------- Vision paths (mocked Gemini)

def test_scanned_pdf_is_routed_to_vision_ocr(isolated_index, uploads_dir) -> None:
    llm = FakeLLM(MEBEVERINE_EXTRACTION)
    pdf = scanned_pdf(render_image(["DUSPATALIN 135 mg", "(scanned leaflet page)"]))
    before = _counts(isolated_index)
    res = LeafletUploader(isolated_index, llm=llm, uploads_dir=uploads_dir).ingest(pdf, "duspatalin_scan.pdf")

    assert res.method == "vision_ocr" and res.pages_ocr == 1 and res.pages_total == 1
    image_parts = [p for p in llm.calls[0]["parts"] if isinstance(p, types.Part)]
    assert len(image_parts) == 1 and image_parts[0].inline_data.mime_type == "image/png"
    assert llm.calls[0]["schema"]["required"][-1] == "sections"
    assert res.drug_generic == "mebeverine" and res.is_new_drug
    assert _counts(isolated_index) == tuple(b + res.chunks_added for b in before)

    # Arabic leaflet text is preserved and retrievable with an Arabic query + Arabic brand name
    assert isolated_index.resolver.resolve("دوسباتالين") == "mebeverine"
    hits = isolated_index.search("ما هي جرعة دوسباتالين؟", top_k=2)
    assert hits[0].chunk.drug_generic == "mebeverine"
    assert hits[0].chunk.section == "dosage_and_administration" and contains_arabic(hits[0].chunk.text)


def test_image_upload_of_known_drug_maps_to_existing_generic(isolated_index, uploads_dir) -> None:
    llm = FakeLLM(PANADOL_AR_EXTRACTION)
    img = render_image(["Panadol Extra"], fmt="JPEG")
    res = LeafletUploader(isolated_index, llm=llm, uploads_dir=uploads_dir).ingest(img, "panadol_box.jpg")
    assert res.method == "vision_ocr"
    assert res.drug_generic == "acetaminophen" and not res.is_new_drug
    assert llm.calls[0]["parts"][-1].inline_data.mime_type == "image/jpeg"

    hits = isolated_index.search("ما هي الجرعة القصوى لبانادول إكسترا؟", top_k=8)
    assert {h.chunk.drug_generic for h in hits} == {"acetaminophen"}       # strict filter still holds
    assert any(h.chunk.source_type == "user_upload" for h in hits)
    assert any(h.chunk.source_type == "openFDA" for h in hits)


def test_vision_requires_llm(isolated_index, uploads_dir) -> None:
    with pytest.raises(UploadError, match="GEMINI_API_KEY"):
        LeafletUploader(isolated_index, llm=None, uploads_dir=uploads_dir).ingest(
            render_image(["some other leaflet"], size=(600, 200)), "x.png")


# ----------------------------------------------------------------------------- live Gemini Vision smoke check

@pytest.mark.live
def test_live_vision_ocr_image_upload(isolated_index, uploads_dir, live_llm) -> None:
    lines = [
        "MOTILIUM (domperidone) 10 mg film-coated tablets - Patient leaflet",
        "What Motilium is used for:",
        "Relief of nausea and vomiting in adults and adolescents 12 years and older.",
        "How to take Motilium:",
        "One 10 mg tablet up to three times per day, maximum 30 mg per day.",
        "Do not take Motilium if you have moderate or severe liver disease.",
        "Possible side effects: dry mouth, diarrhoea, anxiety.",
        "Storage: store below 30 degrees C in the original package.",
    ]
    from src.rag.llm import LLMQuotaError

    try:
        res = LeafletUploader(isolated_index, llm=live_llm, uploads_dir=uploads_dir).ingest(
            render_image(lines), "motilium_photo.png")
    except LLMQuotaError:
        pytest.skip("Gemini free-tier quota exhausted for all configured models")
    assert res.method == "vision_ocr" and res.chunks_added > 0
    assert "domperidone" in res.drug_generic
    assert "dosage_and_administration" in res.sections_found and "storage_and_handling" in res.sections_found
    hits = isolated_index.search("What is the maximum daily dose of Motilium?", top_k=2)
    assert hits[0].chunk.drug_generic == res.drug_generic and hits[0].chunk.source_type == "user_upload"
    assert "30 mg" in " ".join(h.chunk.text for h in hits)
