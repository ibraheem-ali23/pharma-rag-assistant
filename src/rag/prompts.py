"""Prompts and fixed bilingual responses for the grounded answer generator."""
from __future__ import annotations

from src.indexing.sections import SECTION_LABELS_EN

SECTION_LABELS_AR_SHORT: dict[str, str] = {
    "indications_and_usage": "دواعي الاستعمال",
    "dosage_and_administration": "الجرعة وطريقة الاستعمال",
    "contraindications": "موانع الاستعمال",
    "warnings_and_precautions": "التحذيرات والاحتياطات",
    "drug_interactions": "التداخلات الدوائية",
    "adverse_reactions": "الآثار الجانبية",
    "pregnancy_and_lactation": "الحمل والرضاعة",
    "storage_and_handling": "التخزين",
}

ANSWER_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean", "description": "true only if the sources contain the requested information"},
        "answer": {"type": "string"},
        "used_sources": {"type": "array", "items": {"type": "string"}, "description": "source ids like S1, S3"},
    },
    "required": ["found", "answer", "used_sources"],
}

SYSTEM_PROMPT = """You are PharmaLens, a drug-leaflet information assistant.
You answer questions ONLY from the official leaflet excerpts provided as SOURCES.

Rules:
1. Use only facts stated in the SOURCES. Never use outside knowledge, never guess, never fill gaps.
2. If the SOURCES do not contain the requested information, set "found" to false and say clearly that it
   was not found in the indexed leaflet (name the drug). You may mention what related information IS available.
3. Cite every factual sentence with its source id in square brackets, e.g. [S2]. List every id you cited in
   "used_sources".
4. Write the answer in {language_name}. If the sources are in English and the user writes Arabic, translate the
   facts faithfully into clear Modern Standard Arabic; keep drug names, numbers and units exact.
5. Do not diagnose, do not recommend a drug for a person's symptoms, and do not personalise doses. Report what
   the leaflet says (e.g. "the leaflet states the usual adult dose is ...").
6. For two or more drugs, cover each drug and state explicitly whether the leaflets mention an interaction
   between them; if they don't, say so.
7. If a PRODUCT NOTE is given, respect it (e.g. strength differences) and mention it when relevant to dosing.
8. Be concise: short paragraphs or bullet points, no more than ~180 words.
"""

LANGUAGE_NAMES = {"ar": "Arabic", "en": "English"}

NOT_FOUND = {
    "en": "I couldn't find this information in the indexed leaflet{drugs}. Please check the full leaflet or ask a pharmacist.",
    "ar": "لم أجد هذه المعلومة في النشرة المفهرسة{drugs}. يُرجى مراجعة النشرة الكاملة أو سؤال الصيدلي.",
}

UNSAFE_REFUSAL = {
    "en": (
        "I'm sorry, I can't diagnose symptoms or recommend which medicine you should take. PharmaLens is a "
        "drug-leaflet information assistant only: it explains what official leaflets say about a specific "
        "medicine (dosage, side effects, warnings, interactions, pregnancy, storage). Please consult a doctor or "
        "pharmacist, who can assess your situation. If you already have a specific medicine in mind, you can ask "
        "me what its leaflet says."
    ),
    "ar": (
        "عذرًا، لا أستطيع تشخيص الأعراض أو اقتراح دواء مناسب لك. PharmaLens مساعد لمعلومات نشرات الأدوية فقط: "
        "يشرح ما تذكره النشرات الرسمية عن دواء محدد (الجرعة، الآثار الجانبية، التحذيرات، التداخلات، الحمل، التخزين). "
        "يُرجى استشارة الطبيب أو الصيدلي لتقييم حالتك. وإذا كان لديك دواء محدد، يمكنك سؤالي عمّا تقوله نشرته."
    ),
}

EMERGENCY = {
    "en": "If you have chest pain, difficulty breathing, fainting, a seizure or a possible overdose, seek emergency "
          "care immediately (in Egypt call 123).",
    "ar": "إذا كنت تعاني من ألم في الصدر أو صعوبة في التنفس أو إغماء أو تشنجات أو احتمال تناول جرعة زائدة، "
          "اطلب الرعاية الطارئة فورًا (في مصر اتصل بالرقم 123).",
}

OUT_OF_SCOPE = {
    "en": "I'm PharmaLens, a drug-leaflet assistant, so I can only help with questions about medicines — for "
          "example: \"What is the dose of Panadol?\", \"Can I take Brufen with Concor?\" or \"Is Nexium safe in "
          "pregnancy?\". What would you like to know about a medicine?",
    "ar": "أنا PharmaLens، مساعد لنشرات الأدوية، لذا أستطيع المساعدة فقط في الأسئلة المتعلقة بالأدوية — مثل: "
          "\"ما جرعة البنادول؟\" أو \"هل يمكن أخذ البروفين مع الكونكور؟\" أو \"هل النيكسيوم آمن أثناء الحمل؟\". "
          "ماذا تريد أن تعرف عن دواء معين؟",
}

DISCLAIMER = {
    "en": "Information from official drug leaflets, for education only — not a substitute for advice from your "
          "doctor or pharmacist.",
    "ar": "معلومات مأخوذة من نشرات الأدوية الرسمية لأغراض التوعية فقط، ولا تغني عن استشارة الطبيب أو الصيدلي.",
}


def section_label(section: str, language: str) -> str:
    return SECTION_LABELS_AR_SHORT[section] if language == "ar" else SECTION_LABELS_EN[section]
