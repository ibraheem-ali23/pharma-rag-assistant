"""Phase 1 verification: data pipeline, brand mapping, section-aware chunking and hybrid search."""
from __future__ import annotations

import json
import re

import pytest

from src.brands import BrandResolver
from src.config import BRAND_MAPPING_PATH, LEAFLETS_DIR
from src.indexing.bm25_store import BM25Store, bm25_tokenize
from src.indexing.chunker import chunk_leaflet, chunk_text, load_leaflets
from src.models import SECTION_NAMES, Leaflet
from src.text_utils import contains_arabic

REQUIRED = ("indications_and_usage", "dosage_and_administration", "warnings_and_precautions")


def _ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# ----------------------------------------------------------------------------- leaflets

@pytest.fixture(scope="module")
def leaflets() -> list[tuple[Leaflet, object]]:
    return load_leaflets(LEAFLETS_DIR)


def test_at_least_50_drugs_with_valid_sections(leaflets) -> None:
    valid = [
        l for l, _ in leaflets
        if set(l.sections) == set(SECTION_NAMES)
        and all(l.sections[s].strip() for s in REQUIRED)
        and len(l.non_empty_sections()) >= 5
    ]
    assert len(valid) >= 50, f"only {len(valid)} complete leaflets"


def test_leaflet_metadata_is_consistent(leaflets) -> None:
    for leaflet, path in leaflets:
        assert path.stem == leaflet.drug_generic
        assert leaflet.source_type == "openFDA"
        assert leaflet.set_id and leaflet.effective_time
        for text in leaflet.sections.values():
            assert "<" not in text or not re.search(r"</?[a-z]+[^>]*>", text), "HTML left in text"
            assert "  " not in text, "unnormalized whitespace"


def test_key_drugs_present(leaflets) -> None:
    keys = {l.drug_generic for l, _ in leaflets}
    for must in ("acetaminophen", "ibuprofen", "diclofenac", "aspirin", "amoxicillin", "azithromycin",
                 "ciprofloxacin", "metformin", "bisoprolol", "amlodipine", "atorvastatin", "omeprazole",
                 "esomeprazole", "pantoprazole", "cetirizine", "loratadine", "montelukast", "albuterol",
                 "insulin_glargine"):
        assert must in keys, must


# ----------------------------------------------------------------------------- brand mapping

def test_brand_mapping_file_integrity(leaflets) -> None:
    data = json.loads(BRAND_MAPPING_PATH.read_text(encoding="utf-8"))
    keys = {l.drug_generic for l, _ in leaflets}
    assert len(data["brands"]) >= 80
    for b in data["brands"]:
        assert b["generic"] in keys, b
        assert contains_arabic(b["brand_ar"]) and not contains_arabic(b["brand_en"]), b


EN_BRANDS = {
    "Panadol": "acetaminophen", "Cataflam": "diclofenac", "Augmentin": "amoxicillin_clavulanate",
    "Brufen": "ibuprofen", "Concor": "bisoprolol", "Glucophage": "metformin", "Controloc": "pantoprazole",
    "Nexium": "esomeprazole", "Zyrtec": "cetirizine", "Zithromax": "azithromycin", "Ventolin": "albuterol",
    "Lantus": "insulin_glargine", "panadol": "acetaminophen", "NEXIUM": "esomeprazole",
}
AR_BRANDS = {
    "بانادول": "acetaminophen", "كتافلام": "diclofenac", "أوجمنتين": "amoxicillin_clavulanate",
    "بروفين": "ibuprofen", "كونكور": "bisoprolol", "جلوكوفاج": "metformin", "كونترولوك": "pantoprazole",
    "نيكسيوم": "esomeprazole", "زيرتك": "cetirizine", "زيثروماكس": "azithromycin", "فنتولين": "albuterol",
}
AR_VARIANTS = {  # spelling variants, hamza-less forms, generic names, INN synonyms
    "بنادول": "acetaminophen", "كاتافلام": "diclofenac", "اوجمنتين": "amoxicillin_clavulanate",
    "باراسيتامول": "acetaminophen", "ميتفورمين": "metformin", "paracetamol": "acetaminophen",
    "salbutamol": "albuterol", "Panadool": "acetaminophen",
}


@pytest.mark.parametrize("name,generic", EN_BRANDS.items())
def test_resolves_english_brands(resolver: BrandResolver, name: str, generic: str) -> None:
    assert resolver.resolve(name) == generic


@pytest.mark.parametrize("name,generic", AR_BRANDS.items())
def test_resolves_arabic_brands(resolver: BrandResolver, name: str, generic: str) -> None:
    assert resolver.resolve(name) == generic


@pytest.mark.parametrize("name,generic", AR_VARIANTS.items())
def test_resolves_variants_and_synonyms(resolver: BrandResolver, name: str, generic: str) -> None:
    assert resolver.resolve(name) == generic


def test_every_mapped_brand_resolves(resolver: BrandResolver) -> None:
    data = json.loads(BRAND_MAPPING_PATH.read_text(encoding="utf-8"))
    wrong = [
        (name, b["generic"], resolver.resolve(name))
        for b in data["brands"] for name in (b["brand_en"], b["brand_ar"])
        if resolver.resolve(name) != b["generic"]
    ]
    assert not wrong, wrong


@pytest.mark.parametrize("text,expected", [
    ("ما هي جرعة البنادول للأطفال؟", {"acetaminophen"}),
    ("هل يمكن أخذ الكونكور مع الجلوكوفاج", {"bisoprolol", "metformin"}),
    ("Can I take Brufen with Concor?", {"ibuprofen", "bisoprolol"}),
    ("What are the side effects?", set()),
])
def test_detects_drug_mentions_in_sentences(resolver: BrandResolver, text: str, expected: set[str]) -> None:
    assert {m.generic for m in resolver.detect(text)} == expected


# ----------------------------------------------------------------------------- chunking

def test_chunker_respects_section_boundaries(leaflets) -> None:
    for leaflet, path in leaflets:
        for chunk in chunk_leaflet(leaflet, source_file=path.name):
            assert chunk.section in SECTION_NAMES
            assert f"::{chunk.section}::" in chunk.chunk_id
            # the chunk text must come entirely from its own section
            assert _ws(chunk.text) in _ws(leaflet.sections[chunk.section]), chunk.chunk_id


def test_chunks_carry_rich_metadata(leaflets, resolver: BrandResolver) -> None:
    leaflet, path = next((l, p) for l, p in leaflets if l.drug_generic == "acetaminophen")
    chunks = chunk_leaflet(leaflet, source_file=path.name, brand_names=resolver.brands_for("acetaminophen"))
    assert chunks
    meta = chunks[0].metadata()
    assert meta["drug_generic"] == "acetaminophen"
    assert "Panadol" in meta["brand_names"] and "بانادول" in meta["brand_names"]
    assert meta["source_file"] == "acetaminophen.json"
    assert meta["source_type"] == "openFDA"
    assert {c.section for c in chunks} == set(leaflet.non_empty_sections())


def test_chunk_text_sizes_and_overlap() -> None:
    text = " ".join(f"Sentence number {i} talks about dosing in adults." for i in range(60))
    chunks = chunk_text(text, target_chars=300, overlap_chars=80)
    assert len(chunks) > 5
    assert all(len(c) <= 360 for c in chunks)
    assert chunks[0].split(". ")[-1].rstrip(".") in chunks[1]  # sentence-level overlap


def test_bm25_tokenizer_unifies_arabic_forms() -> None:
    assert bm25_tokenize("الجرعة") == bm25_tokenize("جرعة")
    assert bm25_tokenize("الرضاعة") == bm25_tokenize("رضاعة")
    assert bm25_tokenize("pregnancy")[0].startswith("pregnan")


# ----------------------------------------------------------------------------- persisted hybrid index

def test_index_is_persisted_and_consistent(index) -> None:
    manifest = index.manifest()
    assert manifest["num_drugs"] >= 50
    assert manifest["num_chunks"] == manifest["vector_count"] == len(index.chunks) == len(index.bm25)
    reloaded = BM25Store.load(index.index_dir)
    assert reloaded.ids == index.bm25.ids


EN_QUERIES = [
    ("What is the recommended dose of ibuprofen for adults?", "ibuprofen", "dosage_and_administration"),
    ("Can I take Nexium during pregnancy?", "esomeprazole", "pregnancy_and_lactation"),
    ("What are the side effects of Glucophage?", "metformin", "adverse_reactions"),
    ("How should Lantus insulin be stored?", "insulin_glargine", "storage_and_handling"),
    ("Who should not take Augmentin?", "amoxicillin_clavulanate", "contraindications"),
    ("warfarin interactions with other drugs", "warfarin", "drug_interactions"),
]
AR_QUERIES = [
    ("ما هي جرعة البنادول للكبار؟", "acetaminophen", "dosage_and_administration"),
    ("ما هي الآثار الجانبية للميتفورمين؟", "metformin", "adverse_reactions"),
    ("هل يمكن استخدام نيكسيوم أثناء الحمل والرضاعة؟", "esomeprazole", "pregnancy_and_lactation"),
    ("ما هي موانع استعمال الكتافلام؟", "diclofenac", "contraindications"),
    ("كيف يتم تخزين اللانتوس؟", "insulin_glargine", "storage_and_handling"),
    ("ما هي التداخلات الدوائية للوارفارين؟", "warfarin", "drug_interactions"),
]


@pytest.mark.parametrize("query,drug,section", EN_QUERIES + AR_QUERIES)
def test_hybrid_search_finds_relevant_chunks(index, query: str, drug: str, section: str) -> None:
    results = index.search(query, top_k=5)
    assert results, "no results"
    assert results[0].chunk.drug_generic == drug
    assert section in {r.chunk.section for r in results[:3]}, [(r.chunk.section, r.score) for r in results]


def test_hybrid_uses_both_retrievers(index) -> None:
    results = index.search("ibuprofen maximum daily dose", top_k=10)
    assert any(r.dense_rank is not None for r in results)
    assert any(r.sparse_rank is not None for r in results)


@pytest.mark.parametrize("query,acceptable", [
    ("دواء لعلاج ارتفاع ضغط الدم", {"bisoprolol", "amlodipine", "lisinopril", "enalapril", "losartan",
                                    "valsartan", "metoprolol", "carvedilol", "hydrochlorothiazide",
                                    "spironolactone", "furosemide"}),
    ("medicine for high blood pressure", {"bisoprolol", "amlodipine", "lisinopril", "enalapril", "losartan",
                                          "valsartan", "metoprolol", "carvedilol", "hydrochlorothiazide",
                                          "spironolactone", "furosemide"}),
    ("علاج حرقة المعدة وقرحة المعدة", {"omeprazole", "esomeprazole", "pantoprazole", "lansoprazole", "famotidine"}),
])
def test_dense_cross_lingual_without_drug_names(index, query: str, acceptable: set[str]) -> None:
    """No brand/generic in the query: the multilingual dense retriever must find the right drug class."""
    results = index.search(query, top_k=5)
    assert any(r.chunk.drug_generic in acceptable for r in results), [r.chunk.drug_generic for r in results]


def test_user_upload_source_type(tmp_path, resolver: BrandResolver, index) -> None:
    from src.indexing.hybrid_index import HybridIndex

    temp = HybridIndex(tmp_path, embedder=index.embedder, resolver=resolver)
    leaflet = Leaflet(
        drug_generic="acetaminophen", display_name="Panadol Extra (uploaded)", category="analgesic",
        source_type="user_upload",
        sections={"dosage_and_administration": "Adults: take 1 to 2 caplets every 4 to 6 hours. Do not exceed 8 caplets in 24 hours."},
    )
    added = temp.add_leaflet(leaflet, source_file="panadol_extra.pdf")
    assert len(added) == 1 and added[0].source_type == "user_upload"
    hit = temp.search("جرعة بانادول اكسترا", top_k=1)[0].chunk
    assert hit.source_type == "user_upload" and hit.source_file == "panadol_extra.pdf"


@pytest.mark.parametrize("transcript,generic", [
    ("محيال أثار والجانبية للبان الدولة", "acetaminophen"),        # whisper tiny for "للبانادول"
    ("مهيج راتل أو جمنا تيني للأطفالي", "amoxicillin_clavulanate"),  # "الأوجمنتين"
    ("هل أقدروا أخذ أبروفين مع كون كور", "bisoprolol"),               # "كونكور"
    ("إذا يخزن الجلوك فاجي", "metformin"),                             # "الجلوكوفاج"
])
def test_brand_split_by_speech_recognition_is_detected(resolver: BrandResolver, transcript: str, generic: str) -> None:
    assert generic in [m.generic for m in resolver.detect(transcript)]


@pytest.mark.parametrize("text", ["ما هي أفضل طريقة للنوم؟", "هل الكحول مع المضاد الحيوي خطر", "How do I sleep better at night?"])
def test_split_matching_does_not_invent_drugs(resolver: BrandResolver, text: str) -> None:
    assert resolver.detect(text) == []
