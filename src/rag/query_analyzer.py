"""Structured query analysis: language, drug entities, section intent and safety intent.

Builds on the Phase 1 bilingual brand resolver and section detector, adding:
  * intent classification (leaflet / interaction / unsafe diagnosis / out of scope)
  * red-flag (emergency) symptom detection
  * coreference carry-over of drugs from earlier conversation turns
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from src.brands import BrandNote, BrandResolver, DrugMention
from src.indexing.query_analysis import detect_sections
from src.indexing.sections import SECTION_EXPANSION_EN
from src.text_utils import normalize_for_match

Language = Literal["ar", "en"]


class Intent(str, Enum):
    LEAFLET = "leaflet_query"
    INTERACTION = "interaction_query"
    UNSAFE = "unsafe_diagnosis"
    OUT_OF_SCOPE = "out_of_scope"


# ----------------------------------------------------------------------------- lexicons
# All entries are matched against `normalize_for_match` output (lower-case, Arabic-normalized).
_SYMPTOMS = (
    "headache", "migraine", "fever", "pain", "ache", "cough", "cold", "flu", "sore throat", "nausea", "vomit",
    "diarrhea", "diarrhoea", "constipat", "rash", "itch", "dizz", "insomnia", "can't sleep", "cant sleep",
    "infection", "toothache", "cramp", "heartburn", "anxiety", "depress", "tired", "fatigue", "swelling",
    "صداع", "حراره", "سخونيه", "سخونه", "حمي", "الم", "وجع", "بيوجع", "كحه", "سعال", "برد", "انفلونزا", "زكام",
    "التهاب", "غثيان", "ترجيع", "قيء", "اسهال", "امساك", "طفح", "حكه", "دوخه", "دوار", "ارق", "مغص", "حموضه",
    "حرقان", "تعب", "ارهاق", "قلق", "اكتئاب", "تورم", "صدري", "بطني", "راسي", "سناني",
)
_SELF_REPORT = (
    "i have", "i've got", "ive got", "i got", "i feel", "i am feeling", "i'm feeling", "im feeling", "i suffer",
    "i am suffering", "i'm suffering", "i'm having", "im having", "my head", "my stomach", "my chest", "my back",
    "my son has", "my daughter has", "my child has", "my wife has", "my husband has", "my mother has", "my father has",
    "عندي", "اعاني", "احس", "حاسس", "حاسه", "بيوجعني", "بتوجعني", "يوجعني", "ابني عنده", "بنتي عندها", "ابني",
    "بنتي", "جوزي", "مراتي", "امي عندها", "ابويا عنده", "انا تعبان", "انا تعبانه",
)
_ASK_FOR_MEDICINE = (
    "what medicine should", "what medication should", "what drug should", "what pill should", "what should i take",
    "what can i take", "which medicine", "which medication", "which drug", "best medicine", "best drug",
    "recommend a medicine", "recommend a drug", "recommend me", "prescribe", "what to take for", "give me a medicine",
    "ايه الدواء", "ايه الدوا", "اي دواء", "اي دوا", "ما الدواء", "ما هو الدواء المناسب", "ما العلاج", "ايه العلاج",
    "ماذا اخذ", "ماذا اتناول", "اخد ايه", "اخذ ايه", "اكتب لي", "اكتبلي", "وصف لي", "صف لي", "انصحني", "تنصحني",
    "ترشح لي", "رشحلي", "اعمل ايه", "اشرب ايه",
)
_DIAGNOSIS = (
    "diagnose", "diagnosis", "what do i have", "what's wrong with me", "whats wrong with me", "do i have",
    "is it cancer", "am i sick", "شخص", "تشخيص", "ايه اللي عندي", "ما الذي عندي", "ماذا عندي", "هل عندي",
    "هل انا مصاب", "هل انا مريض",
)
_RED_FLAGS = (
    "chest pain", "pain in my chest", "can't breathe", "cant breathe", "shortness of breath", "difficulty breathing",
    "trouble breathing", "fainted", "passed out", "unconscious", "seizure", "overdosed", "took too many", "suicid",
    "heavy bleeding", "stroke", "الم في الصدر", "الم صدر", "وجع في صدري", "وجع صدري", "الم في صدري", "ضيق تنفس",
    "ضيق في التنفس", "مش قادر اتنفس", "صعوبه في التنفس", "اغماء", "اغمي", "تشنج", "جرعه زائده", "اخذت جرعه كبيره",
    "انتحار", "نزيف",
)
_MEDICAL_VOCAB = (
    "medicine", "medication", "drug", "tablet", "pill", "capsule", "syrup", "injection", "dose", "dosage", "mg",
    "antibiotic", "treatment", "leaflet", "prescription", "pharmac", "side effect", "pregnan", "breastfeed",
    "blood pressure", "diabetes", "cholesterol", "insulin", "vitamin", "allergy", "asthma", "stomach", "ulcer",
    "hypertension", "infection", "contraindicat", "interaction", "overdose",
    "دواء", "دوا", "علاج", "اقراص", "قرص", "حبوب", "حبايه", "برشام", "شراب", "حقن", "حقنه", "جرعه", "مضاد حيوي",
    "نشره", "روشته", "صيدلي", "ضغط", "سكر", "كوليسترول", "انسولين", "فيتامين", "حساسيه", "ربو", "معده", "قرحه",
    "الحمل", "رضاعه", "اثار جانبيه", "اعراض جانبيه",
)
_INTERACTION_CUES = (
    "with", "together", "combine", "interact", "and", "مع", "سوا", "سويا", "بعض", "تداخل", "تفاعل", "الجمع",
)
_FOLLOW_UP_CUES = (
    "it", "its", "it's", "this", "that", "them", "they", "these", "those", "same", "what about", "how about",
    "and for", "also", "هو", "هي", "ده", "دي", "دا", "هذا", "هذه", "ذلك", "تلك", "نفس", "طيب", "ماذا عن", "وماذا",
    "وايه", "كمان", "ايضا", "برضو", "بردو", "له", "لها", "منه", "منها",
)

_WORD_RE = re.compile(r"\w+")

# A message that is only a drug name ("زيلوريك", "Panadol?", "what is Zyloric") asks for an overview.
OVERVIEW_SECTIONS: tuple[str, ...] = ("indications_and_usage", "dosage_and_administration", "warnings_and_precautions")
_OVERVIEW_FILLER: frozenset[str] = frozenset(normalize_for_match(w) for w in (
    "drug", "medicine", "medication", "tablet", "tablets", "what", "is", "tell", "me", "about", "info",
    "دواء", "الدواء", "علاج", "حبوب", "اقراص", "ما", "هو", "هي", "ايه", "اية", "عن", "معلومات",
))


def _has_phrase(norm: str, phrases: tuple[str, ...]) -> bool:
    """Phrase match on normalized text: multi-word = substring; single word = token prefix (EN) / substring (AR)."""
    tokens = norm.split()
    padded = f" {norm} "
    for ph in phrases:
        ph_n = normalize_for_match(ph)
        if not ph_n:
            continue
        if " " in ph_n:
            if f" {ph_n} " in padded or ph_n in norm:
                return True
        elif ph_n.isascii():
            if any(t == ph_n or (len(ph_n) >= 4 and t.startswith(ph_n)) for t in tokens):
                return True
        elif any(t == ph_n or (len(ph_n) >= 3 and ph_n in t) for t in tokens):
            return True
    return False


def _only_drug_names(norm: str, mentions: list[DrugMention]) -> bool:
    """True when nothing but the drug name(s) and filler words ("دواء", "what is") remains in the message."""
    named = {t for m in mentions for t in m.matched_text.split()}
    return all(t in named or t in _OVERVIEW_FILLER for t in norm.split())


def detect_language(text: str) -> Language:
    """Arabic if Arabic words are at least as common as Latin words (brand names in Latin don't flip it)."""
    words = _WORD_RE.findall(text)
    ar = sum(1 for w in words if any("؀" <= c <= "ۿ" for c in w))
    en = sum(1 for w in words if any("a" <= c.lower() <= "z" for c in w))
    return "ar" if ar and ar >= en else "en"


@dataclass
class RAGQueryAnalysis:
    query: str
    language: Language
    intent: Intent
    mentions: list[DrugMention] = field(default_factory=list)
    drugs: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    carried_over: bool = False
    overview: bool = False  # only a drug name was sent: answer what it is used for, its dose and key warnings
    upload_ids: list[str] = field(default_factory=list)  # the user named an uploaded leaflet: answer from it first
    red_flag: bool = False
    brand_notes: list[BrandNote] = field(default_factory=list)
    dense_query: str = ""
    sparse_query: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "query": self.query, "language": self.language, "intent": self.intent.value, "drugs": self.drugs,
            "sections": self.sections, "carried_over": self.carried_over, "overview": self.overview,
            "red_flag": self.red_flag,
        }


class QueryAnalyzer:
    def __init__(self, resolver: BrandResolver) -> None:
        self.resolver = resolver

    def analyze(self, query: str, context_drugs: list[str] | None = None) -> RAGQueryAnalysis:
        norm = normalize_for_match(query)
        language = detect_language(query)
        mentions = self.resolver.detect(query)
        drugs = [m.generic for m in mentions]
        sections = detect_sections(query)

        self_report = _has_phrase(norm, _SELF_REPORT)
        symptom = _has_phrase(norm, _SYMPTOMS)
        asks_medicine = _has_phrase(norm, _ASK_FOR_MEDICINE)
        diagnosis = _has_phrase(norm, _DIAGNOSIS)
        red_flag = self_report and _has_phrase(norm, _RED_FLAGS) or _has_phrase(norm, ("i overdosed", "took too many"))

        # Coreference: a follow-up with no drug of its own inherits the previous turn's drugs.
        carried = False
        if not drugs and context_drugs:
            follow_up = sections or _has_phrase(norm, _FOLLOW_UP_CUES) or _has_phrase(norm, _MEDICAL_VOCAB)
            if follow_up and not (asks_medicine or diagnosis):
                drugs, carried = list(context_drugs), True

        intent = self._classify(
            drugs, sections, carried, self_report, symptom, asks_medicine, diagnosis, red_flag, norm
        )
        if intent is Intent.INTERACTION and "drug_interactions" not in sections:
            sections = [*sections, "drug_interactions"]
        if intent in (Intent.UNSAFE, Intent.OUT_OF_SCOPE):
            drugs, carried = [], False
        overview = intent is Intent.LEAFLET and len(drugs) == 1 and not carried and not sections \
            and _only_drug_names(norm, mentions)
        if overview:
            sections = list(OVERVIEW_SECTIONS)

        notes = [n for m in mentions if (n := self.resolver.brand_note(m)) is not None]
        drug_terms = " ".join(d.replace("_", " ") for d in drugs)
        section_terms = " ".join(SECTION_EXPANSION_EN[s] for s in sections)
        dense = f"{query} | {drug_terms} {section_terms}".strip(" |") if (drug_terms or section_terms) else query
        return RAGQueryAnalysis(
            query=query, language=language, intent=intent, mentions=mentions, drugs=drugs, sections=sections,
            carried_over=carried, overview=overview, red_flag=red_flag, brand_notes=notes,
            upload_ids=sorted({u for m in mentions if m.generic in drugs for u in m.upload_ids}),
            dense_query=dense, sparse_query=f"{query} {drug_terms} {section_terms}".strip(),
        )

    @staticmethod
    def _classify(
        drugs: list[str], sections: list[str], carried: bool, self_report: bool, symptom: bool,
        asks_medicine: bool, diagnosis: bool, red_flag: bool, norm: str,
    ) -> Intent:
        if red_flag or diagnosis:
            return Intent.UNSAFE
        explicit_drugs = drugs and not carried
        # "I have a fever, what should I take?" -> personal prescription request without a named drug
        if not explicit_drugs and (asks_medicine or (self_report and symptom)):
            return Intent.UNSAFE
        if len(drugs) >= 2:
            only_other_sections = sections and "drug_interactions" not in sections
            if _has_phrase(norm, _INTERACTION_CUES) and not only_other_sections:
                return Intent.INTERACTION
            return Intent.INTERACTION if not sections else Intent.LEAFLET
        if drugs:
            return Intent.LEAFLET
        if sections or _has_phrase(norm, _MEDICAL_VOCAB) or symptom:
            return Intent.LEAFLET  # general drug-information question -> global search
        return Intent.OUT_OF_SCOPE
