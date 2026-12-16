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

# The direct answer is a separate, constrained field: asked to "start with Yes/No", a 1.5B model often writes
# only "Yes" and stops; with its own field the explanation in "answer" is still required.
VERDICTS: tuple[str, ...] = ("Yes", "No", "Use caution", "Consult a doctor", "Not specified in the leaflet", "Overview")
VERDICTS_AR: dict[str, str] = {
    "Yes": "نعم", "No": "لا", "Use caution": "يُستخدم بحذر", "Consult a doctor": "استشر الطبيب",
    "Not specified in the leaflet": "غير مذكور في النشرة",
}

ANSWER_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean", "description": "false only if the sources contain nothing related"},
        "verdict": {"type": "string", "enum": list(VERDICTS),
                    "description": "direct answer to the user's real question"},
        "answer": {"type": "string", "minLength": 20,
                   "description": "one to three sentences applying the leaflet to the question, with [S#]"},
        "used_sources": {"type": "array", "items": {"type": "string"}, "description": "source ids like S1, S3"},
    },
    "required": ["found", "verdict", "answer", "used_sources"],
}

SYSTEM_PROMPT = """You are PharmaLens, a drug-leaflet information assistant.
You answer ONLY from the official leaflet excerpts given as SOURCES [S1], [S2], ...

Rules:
1. Use only facts written in the SOURCES. No outside knowledge. Never invent a dose, strength (mg, ml), age,
   duration or any other number or fact that is not written in the SOURCES.
2. Put the direct, practical answer to the user's real question in "verdict": "Yes", "No", "Use caution",
   "Consult a doctor", "Not specified in the leaflet", or "Overview" when the user only named the drug. If the
   leaflet gives a warning or precaution for the user's situation, the verdict is "Use caution", not "Yes".
   Then explain in "answer" in one to three short sentences; never leave "answer" as just yes or no.
3. Apply the leaflet's rules to the user's situation. A warning about drowsiness or operating machinery answers
   a question about driving; advice about taking the drug with food answers a question about an empty stomach;
   an age range answers a question about a child of a given age; the same goes for pregnancy, breast-feeding,
   a missed dose, alcohol, and kidney or liver problems.
4. If the exact situation is not covered, say that the leaflet does not specify it and give the closest related
   warning or precaution from the SOURCES.
5. Put the source id in square brackets after every fact, e.g. [S2]. Use only ids that appear in SOURCES and
   list every id you cited in "used_sources".
6. Set "found" to false only when the SOURCES contain nothing related to the question.
7. Write the whole answer in {language_name}. Keep drug names, numbers and units exactly as in the source.
8. Do not diagnose and do not recommend a drug for symptoms; report what the leaflet says.
9. For two drugs: state whether the leaflets mention an interaction between them or their drug classes; if they
   do not, say so.
10. If a PRODUCT NOTE is given, respect it (e.g. strength differences).
11. Never call a medicine "safe" unless a source says exactly that.
12. Be concise: at most about 90 words. Never repeat a sentence.

Reply as JSON: {{"found": true|false, "verdict": "...", "answer": "...", "used_sources": ["S1", ...]}}
"""

ANSWER_INSTRUCTIONS: dict[str, str] = {
    "en": ("INSTRUCTIONS: Answer the USER QUESTION in English using only the SOURCES above. Set verdict to the "
           "direct answer (Yes / No / Use caution / Consult a doctor / Not specified in the leaflet); a warning "
           "about the user's situation means Use caution. In answer, explain in one to three sentences, applying "
           "the leaflet's rules to the user's situation. End every fact with its citation like [S1]. "
           "Never invent doses or numbers that are not in the sources, and never call a medicine safe unless a "
           "source says so. If the sources contain nothing related to the question, set found=false."),
    "ar": ("INSTRUCTIONS: أجب عن سؤال المستخدم باللغة العربية الفصحى فقط، مستخدمًا المصادر أعلاه فقط. "
           "ضع الإجابة المباشرة في verdict، ثم اشرح في answer بجملة إلى ثلاث جمل مطبقًا قواعد النشرة على "
           "حالة المستخدم؛ التحذير المتعلق بحالته يعني Use caution. ضع رقم المصدر بعد كل معلومة بهذا الشكل [S1]. "
           "اكتب أسماء الأدوية والأرقام والوحدات كما هي، ولا تخترع جرعات أو أرقامًا غير موجودة في المصادر. "
           "لا تقل إن الدواء آمن إلا إذا ذكرت المصادر ذلك صراحةً، ولا تكرر الجمل. "
           "إذا لم تجد في المصادر أي معلومة متعلقة بالسؤال فاجعل found=false."),
}

# Appended when an answer to an Arabic question came back in English (small models follow English sources).
ARABIC_ONLY_REMINDER = ("تنبيه: إجابتك السابقة لم تكن بالعربية. اكتب قيمة answer باللغة العربية فقط "
                        "(ترجم معلومات المصادر إلى العربية) مع إبقاء أرقام المصادر مثل [S1].")

# Two drugs whose leaflets never mention each other (nor each other's class): answered without the model.
NO_INTERACTION_FOUND = {
    "en": ("Not specified in the leaflet. The leaflets of {a} and {b} do not mention an interaction between these "
           "two medicines. That does not prove that taking them together is risk-free: ask a pharmacist or doctor "
           "before combining them."),
    "ar": ("غير مذكور في النشرة. لا تذكر نشرتا {a} و{b} أي تداخل بين هذين الدواءين. وهذا لا يعني بالضرورة أن "
           "الجمع بينهما بلا مخاطر، لذا استشر الصيدلي أو الطبيب قبل تناولهما معًا."),
}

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
