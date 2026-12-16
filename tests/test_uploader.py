"""Phase 2: live incremental leaflet upload (PDF text, scanned PDF -> Vision OCR, images)."""
from __future__ import annotations

import io
import json
import sys

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from conftest import FakeLLM
from src.brands import BrandResolver
from src.indexing.hybrid_index import HybridIndex
from src.ingestion.uploader import LeafletUploader, UploadError, structure_text_heuristically
from src.models import SECTION_NAMES
from src.rag.engine import PharmaLensEngine
from src.rag.llm import MediaPart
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


# ----------------------------------------------------------------------------- Vision paths (mocked cloud LLM, single-call extraction)

def test_scanned_pdf_is_routed_to_vision_ocr(isolated_index, uploads_dir) -> None:
    llm = FakeLLM(MEBEVERINE_EXTRACTION)
    pdf = scanned_pdf(render_image(["DUSPATALIN 135 mg", "(scanned leaflet page)"]))
    before = _counts(isolated_index)
    res = LeafletUploader(isolated_index, llm=llm, uploads_dir=uploads_dir).ingest(pdf, "duspatalin_scan.pdf")

    assert res.method == "vision_ocr" and res.pages_ocr == 1 and res.pages_total == 1
    image_parts = [p for p in llm.calls[0]["parts"] if isinstance(p, MediaPart)]
    assert len(image_parts) == 1 and image_parts[0].mime_type == "image/png"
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
    assert llm.calls[0]["parts"][-1].mime_type == "image/jpeg"

    hits = isolated_index.search("ما هي الجرعة القصوى لبانادول إكسترا؟", top_k=8)
    assert {h.chunk.drug_generic for h in hits} == {"acetaminophen"}       # strict filter still holds
    assert any(h.chunk.source_type == "user_upload" for h in hits)
    assert any(h.chunk.source_type == "openFDA" for h in hits)


def test_vision_requires_llm(isolated_index, uploads_dir) -> None:
    with pytest.raises(UploadError, match="needs OCR"):
        LeafletUploader(isolated_index, llm=None, uploads_dir=uploads_dir).ingest(
            render_image(["some other leaflet"], size=(600, 200)), "x.png")


# ----------------------------------------------------------------------------- local OCR (mocked Windows OCR)

class FakeOcr:
    name = "fake-ocr"

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text, self.error = text, error
        self.calls: list[list[bytes]] = []

    def recognize(self, images: list[bytes]) -> str:
        self.calls.append(images)
        if self.error is not None:
            raise self.error
        return self.text


class LocalTextLLM(FakeLLM):
    """A local text-only model: it cannot read images."""

    accepts_images = False


MOTILIUM_OCR = """```
**MOTILIUM (domperidone) 10 mg tablets**
## Indications
Relief of nausea and vomiting in adults.
## Dosage
One 10 mg tablet up to three times per day, maximum 30 mg per day.
## Contraindications
Do not take Motilium with moderate or severe liver disease.
## Side effects
Dry mouth, diarrhoea, anxiety.
## Storage
Store below 30 degrees C.
```"""


def test_local_image_upload_ocrs_then_structures_with_heuristics(isolated_index, uploads_dir) -> None:
    llm, ocr = LocalTextLLM(), FakeOcr(MOTILIUM_OCR)
    res = LeafletUploader(isolated_index, llm=llm, uploads_dir=uploads_dir, ocr=ocr).ingest(
        render_image(["MOTILIUM leaflet photo"]), "motilium_local.png")

    assert res.method == "vision_ocr" and res.pages_ocr == 1 and res.chunks_added > 0
    assert len(ocr.calls) == 1 and len(ocr.calls[0]) == 1 and ocr.calls[0][0][:4] == b"\x89PNG"
    assert llm.calls == []                                   # headings found: no LLM call at all
    assert res.drug_generic == "domperidone" and res.display_name == "Motilium"
    assert {"indications_and_usage", "dosage_and_administration", "contraindications", "adverse_reactions",
            "storage_and_handling"} <= set(res.sections_found)
    hits = isolated_index.search("What is the maximum daily dose of Motilium?", top_k=2)
    assert hits[0].chunk.drug_generic == "domperidone" and "30 mg" in hits[0].chunk.text
    assert "**" not in hits[0].chunk.text and "##" not in hits[0].chunk.text


def test_arabic_ocr_headings_with_hamza_variants_are_recognised() -> None:
    text = "دوسباتالين\nدواعى الاستعمال: القولون العصبي\nالجرعة: قرص ثلاث مرات يوميا\nالأثار الجانبية: دوخة"
    ex = structure_text_heuristically(text)
    assert ex.sections["indications_and_usage"] and ex.sections["dosage_and_administration"]
    assert ex.sections["adverse_reactions"] == "دوخة"


def test_local_scanned_pdf_falls_back_to_text_llm_structuring_without_headings(isolated_index, uploads_dir) -> None:
    llm = LocalTextLLM(MEBEVERINE_EXTRACTION)
    ocr = FakeOcr("دوسباتالين ١٣٥ مجم قرص ثلاث مرات يوميًا قبل الأكل بعشرين دقيقة")
    pdf = scanned_pdf(render_image(["DUSPATALIN arabic scan"]))
    res = LeafletUploader(isolated_index, llm=llm, uploads_dir=uploads_dir, ocr=ocr).ingest(pdf, "dus_local.pdf")
    assert res.method == "vision_ocr" and res.pages_ocr == 1
    assert len(ocr.calls) == 1 and len(llm.calls) == 1        # OCR, then one text-only structuring call
    assert not any(isinstance(p, MediaPart) for p in llm.calls[0]["parts"])
    assert "دوسباتالين" in llm.last_prompt and res.drug_generic == "mebeverine"


def test_local_ocr_with_no_text_is_a_friendly_error(isolated_index, uploads_dir) -> None:
    with pytest.raises(UploadError, match="no readable text") as exc:
        LeafletUploader(isolated_index, llm=LocalTextLLM(), uploads_dir=uploads_dir, ocr=FakeOcr("   ")).ingest(
            render_image(["blank photo"], size=(500, 300)), "blank.png")
    assert "نص مقروء" in exc.value.message_ar


def test_broken_local_ocr_is_a_friendly_error(isolated_index, uploads_dir) -> None:
    from src.ingestion.windows_ocr import OcrUnavailableError

    ocr = FakeOcr(error=OcrUnavailableError("Windows OCR failed: 0x80004005"))
    with pytest.raises(UploadError, match="local OCR") as exc:
        LeafletUploader(isolated_index, llm=LocalTextLLM(), uploads_dir=uploads_dir, ocr=ocr).ingest(
            render_image(["photo"], size=(500, 300)), "photo2.png")
    assert "0x8000" not in str(exc.value) and "التعرّف الضوئي" in exc.value.message_ar


def test_cloud_vision_is_only_a_fallback_when_local_ocr_reads_nothing(isolated_index, uploads_dir) -> None:
    cloud = FakeLLM(MEBEVERINE_EXTRACTION)  # accepts_images=True, like LLM_PROVIDER=gemini
    ocr = FakeOcr("")
    res = LeafletUploader(isolated_index, llm=cloud, uploads_dir=uploads_dir, ocr=ocr).ingest(
        render_image(["faint scan"], size=(640, 400)), "faint.png")
    assert len(ocr.calls) == 1 and any(isinstance(p, MediaPart) for p in cloud.calls[0]["parts"])
    assert res.drug_generic == "mebeverine"


# ----------------------------------------------------------------------------- live OCR smoke check (real Windows OCR)

@pytest.mark.skipif(sys.platform != "win32", reason="Windows built-in OCR")
def test_real_windows_ocr_image_upload_is_indexed_and_searchable(isolated_index, uploads_dir) -> None:
    from src.ingestion.windows_ocr import default_ocr

    lines = [
        "MOTILIUM (domperidone) 10 mg film-coated tablets",
        "What Motilium is used for:",
        "Relief of nausea and vomiting in adults and adolescents 12 years and older.",
        "How to take Motilium:",
        "One 10 mg tablet up to three times per day, maximum 30 mg per day.",
        "Side effects: dry mouth, diarrhoea, anxiety.",
        "Storage: store below 30 degrees C in the original package.",
    ]
    ocr = default_ocr()
    assert ocr is not None
    res = LeafletUploader(isolated_index, llm=None, uploads_dir=uploads_dir, ocr=ocr).ingest(
        render_image(lines), "motilium_photo.png")
    assert res.method == "vision_ocr" and res.chunks_added > 0 and res.seconds < 30
    assert res.drug_generic == "domperidone"
    assert {"indications_and_usage", "dosage_and_administration", "adverse_reactions",
            "storage_and_handling"} <= set(res.sections_found)
    hits = isolated_index.search("What is the maximum daily dose of Motilium?", top_k=2)
    assert hits[0].chunk.drug_generic == res.drug_generic and hits[0].chunk.source_type == "user_upload"
    assert "30 mg" in " ".join(h.chunk.text for h in hits)


# ----------------------------------------------------------------------------- uploaded leaflet priority

TARCAVIX_EXTRACTION = {
    "drug_name": "نر كافيكس",                     # OCR read "تركافيكس" with one dot wrong (ت -> ن)
    "generic_name_en": "paracetamol",
    "brand_names": [],
    "language": "ar",
    "sections": {s: "" for s in SECTION_NAMES} | {
        "indications_and_usage": "يستخدم تركافيكس لخفض الحرارة وتسكين آلام البرد والإنفلونزا.",
        "dosage_and_administration": "البالغون: كيس واحد كل ٦ ساعات، بحد أقصى ٤ أكياس في اليوم.",
        "warnings_and_precautions": "لا يستخدم مع أدوية أخرى تحتوي على الباراسيتامول.",
    },
}


def test_query_for_an_uploaded_brand_is_answered_from_the_upload_first(isolated_index, uploads_dir) -> None:
    from src.rag.query_analyzer import QueryAnalyzer
    from src.rag.retriever import Retriever

    res = LeafletUploader(isolated_index, llm=FakeLLM(TARCAVIX_EXTRACTION), uploads_dir=uploads_dir).ingest(
        render_image(["TARCAVIX leaflet"], size=(700, 300)), "tarcavix.png")
    assert res.drug_generic == "acetaminophen" and res.chunks_added > 0   # same active ingredient as openFDA

    analyzer, retriever = QueryAnalyzer(isolated_index.resolver), Retriever(isolated_index, top_k=3)
    prefix = f"upload:{res.upload_id}::"
    for query in ("تركافيكس", "ما هي جرعة تركافيكس؟"):          # typed correctly, matched despite the OCR dot error
        a = analyzer.analyze(query)
        assert a.drugs == ["acetaminophen"] and a.upload_ids == [res.upload_id], query
        top = retriever.retrieve(a)
        assert top and all(r.chunk.chunk_id.startswith(prefix) for r in top), query
    assert retriever.retrieve(analyzer.analyze("ما هي جرعة تركافيكس؟"))[0].chunk.section == "dosage_and_administration"

    # The named upload's 3 chunks come first; further places are filled from the other sources of the drug.
    wide = Retriever(isolated_index, top_k=5).retrieve(analyzer.analyze("ما هي جرعة تركافيكس؟"))
    named = [r.chunk.chunk_id.startswith(prefix) for r in wide]
    assert named == [True, True, True, False, False]

    # Shared names (generic, openFDA brands) are not "the uploaded leaflet": normal ranking applies.
    for query in ("paracetamol", "Panadol", "باراسيتامول"):
        assert analyzer.analyze(query).upload_ids == [], query


def test_upload_names_survive_a_restart(isolated_index, uploads_dir) -> None:
    from src.brands import BrandResolver

    fresh = BrandResolver(registry_path=uploads_dir / "registry.json")
    mention = fresh.detect("تركافيكس")[0]
    assert mention.generic == "acetaminophen" and len(mention.upload_ids) == 1

