"""Bilingual section vocabulary: labels, query-intent keywords and English expansion terms."""
from __future__ import annotations

SECTION_LABELS_EN: dict[str, str] = {
    "indications_and_usage": "Indications and usage",
    "dosage_and_administration": "Dosage and administration",
    "contraindications": "Contraindications",
    "warnings_and_precautions": "Warnings and precautions",
    "drug_interactions": "Drug interactions",
    "adverse_reactions": "Adverse reactions (side effects)",
    "pregnancy_and_lactation": "Pregnancy and lactation (breastfeeding)",
    "storage_and_handling": "Storage and handling",
}

# Arabic labels are added to every chunk's sparse text so Arabic section words hit BM25.
SECTION_LABELS_AR: dict[str, str] = {
    "indications_and_usage": "دواعي الاستعمال الاستخدام علاج",
    "dosage_and_administration": "الجرعة الجرعات طريقة الاستخدام",
    "contraindications": "موانع الاستعمال",
    "warnings_and_precautions": "تحذيرات احتياطات",
    "drug_interactions": "التداخلات الدوائية تفاعلات",
    "adverse_reactions": "الآثار الجانبية الأعراض الجانبية",
    "pregnancy_and_lactation": "الحمل الرضاعة الحامل المرضع",
    "storage_and_handling": "التخزين الحفظ",
}

# Keywords that signal which section a question is about (matched on normalized text).
SECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "indications_and_usage": (
        "used for", "use for", "indication", "indicated", "treat", "purpose", "what is it for",
        "دواعي", "يستخدم", "تستخدم", "يستعمل", "علاج", "لعلاج", "فائده", "فوائد",
    ),
    "dosage_and_administration": (
        "dose", "dosage", "dosing", "how much", "how many", "how often", "how to take", "administration",
        "maximum daily", "جرعه", "جرعات", "كم مره", "كم حبه", "كم قرص", "طريقه الاستخدام", "طريقه الاستعمال",
        "كيف اخذ", "كيف استخدم",
    ),
    "contraindications": (
        "contraindicat", "should not take", "should not use", "who should not", "must not",
        "موانع", "مانع", "ممنوع", "لا يجوز", "يمنع",
    ),
    "warnings_and_precautions": (
        "warning", "precaution", "safe", "safety", "risk", "caution", "dangerous",
        "تحذير", "تحذيرات", "احتياطات", "امن", "امان", "خطر", "مخاطر", "خطير",
    ),
    "drug_interactions": (
        "interact", "together with", "combine", "take with", "taken with", "mix", "alcohol",
        "تداخل", "تداخلات", "تفاعل", "تفاعلات", "مع بعض", "سويا", "يتعارض", "الجمع بين", "كحول",
    ),
    "adverse_reactions": (
        "side effect", "adverse", "reaction",
        "جانبيه", "اثار جانبيه", "اعراض جانبيه", "اضرار", "مضاعفات",
    ),
    "pregnancy_and_lactation": (
        "pregnan", "breastfeed", "breast feed", "lactation", "nursing",
        "حامل", "الحمل", "حمل", "رضاعه", "الرضاعه", "مرضع", "ترضع",
    ),
    "storage_and_handling": (
        "store", "storage", "refrigerat", "fridge", "temperature", "keep it",
        "تخزين", "خزن", "حفظ", "ثلاجه", "تلاجه", "درجه حراره",
    ),
}

# English terms appended to (often Arabic) queries to steer retrieval toward the intended section.
SECTION_EXPANSION_EN: dict[str, str] = {
    "indications_and_usage": "indications and usage indicated for treatment of",
    "dosage_and_administration": "dosage and administration recommended dose mg daily",
    "contraindications": "contraindications contraindicated in patients",
    "warnings_and_precautions": "warnings and precautions risk",
    "drug_interactions": "drug interactions concomitant use coadministration",
    "adverse_reactions": "adverse reactions side effects most common",
    "pregnancy_and_lactation": "pregnancy lactation breastfeeding nursing mothers",
    "storage_and_handling": "storage store at temperature",
}
