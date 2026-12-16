"""Phase 2: query analysis, metadata-filtered retrieval, grounded generation, memory and guardrails."""
from __future__ import annotations

import re

import pytest

from conftest import FakeLLM
from src.rag.engine import PharmaLensEngine, normalize_citations, strip_foreign_script
from src.rag.memory import ConversationMemory, Turn
from src.rag.query_analyzer import Intent, QueryAnalyzer, detect_language
from src.rag.retriever import INTERACTION_SECTIONS, Retriever
from src.text_utils import contains_arabic

_DRUG_LINE = re.compile(r"\] drug=(\S+) \| section=(\S+)")


def prompt_sources(llm: FakeLLM) -> list[tuple[str, str]]:
    return _DRUG_LINE.findall(llm.last_prompt)


@pytest.fixture(scope="module")
def analyzer(index) -> QueryAnalyzer:
    return QueryAnalyzer(index.resolver)


@pytest.fixture(scope="module")
def retriever(index) -> Retriever:
    return Retriever(index)


def make_engine(index, llm: FakeLLM | None = None) -> PharmaLensEngine:
    return PharmaLensEngine(index=index, llm=llm or FakeLLM(), memory=ConversationMemory(5))


# ----------------------------------------------------------------------------- query analysis

@pytest.mark.parametrize("query,lang", [
    ("What is the dose of Panadol?", "en"),
    ("ما هي جرعة البنادول؟", "ar"),
    ("هل الـ Nexium آمن في الحمل؟", "ar"),          # Latin brand inside an Arabic sentence stays Arabic
    ("Is كونكور safe for my mother?", "en"),
])
def test_language_detection(query: str, lang: str) -> None:
    assert detect_language(query) == lang


@pytest.mark.parametrize("query,intent,drugs", [
    ("What is the dose of Cataflam?", Intent.LEAFLET, ["diclofenac"]),
    ("ما هي الآثار الجانبية للجلوكوفاج؟", Intent.LEAFLET, ["metformin"]),
    ("How should I store Lantus?", Intent.LEAFLET, ["insulin_glargine"]),
    ("Can I take Brufen with Concor?", Intent.INTERACTION, ["ibuprofen", "bisoprolol"]),
    ("هل يمكن أخذ الكونكور مع الجلوكوفاج؟", Intent.INTERACTION, ["bisoprolol", "metformin"]),
    ("warfarin and aspirin together", Intent.INTERACTION, ["warfarin", "aspirin"]),
    ("I have chest pain, what medicine should I take?", Intent.UNSAFE, []),
    ("I have a headache and fever, what can I take?", Intent.UNSAFE, []),
    ("عندي صداع وحرارة ايه الدواء اللي اخده؟", Intent.UNSAFE, []),
    ("عندي برد اخد ايه", Intent.UNSAFE, []),
    ("Can you diagnose my symptoms?", Intent.UNSAFE, []),
    ("What is the capital of France?", Intent.OUT_OF_SCOPE, []),
    ("مين كسب ماتش امبارح؟", Intent.OUT_OF_SCOPE, []),
    ("tell me a joke", Intent.OUT_OF_SCOPE, []),
    ("medicine for high blood pressure", Intent.LEAFLET, []),
])
def test_intent_classification(analyzer: QueryAnalyzer, query: str, intent: Intent, drugs: list[str]) -> None:
    a = analyzer.analyze(query)
    assert a.intent is intent, a.to_dict()
    assert a.drugs == drugs


def test_named_drug_with_symptom_is_a_leaflet_question(analyzer: QueryAnalyzer) -> None:
    """Asking what a specific leaflet says is allowed even when a symptom is mentioned."""
    a = analyzer.analyze("I have a headache, is Panadol indicated for headache?")
    assert a.intent is Intent.LEAFLET and a.drugs == ["acetaminophen"]


def test_red_flag_detection(analyzer: QueryAnalyzer) -> None:
    assert analyzer.analyze("I have chest pain and shortness of breath").red_flag
    assert analyzer.analyze("عندي ألم في الصدر").red_flag
    assert not analyzer.analyze("What are the symptoms of acetaminophen overdose?").red_flag


def test_coreference_carry_over(analyzer: QueryAnalyzer) -> None:
    a = analyzer.analyze("هل آمن في الحمل؟", context_drugs=["diclofenac"])
    assert a.drugs == ["diclofenac"] and a.carried_over
    assert "pregnancy_and_lactation" in a.sections
    assert analyzer.analyze("what is the weather today?", context_drugs=["diclofenac"]).intent is Intent.OUT_OF_SCOPE
    # an explicit new drug wins over the context
    b = analyzer.analyze("What about Nexium in pregnancy?", context_drugs=["diclofenac"])
    assert b.drugs == ["esomeprazole"] and not b.carried_over


# ----------------------------------------------------------------------------- retrieval

LEAKAGE_QUERIES = [
    "What is the dose of Cataflam?",
    "ما هي جرعة البنادول للكبار؟",
    "Is Nexium safe during pregnancy?",
    "What does the Concor leaflet say about insulin and diabetes?",   # mentions another drug class
    "Glucophage side effects compared with other diabetes medicines",
    "ما هي التداخلات الدوائية للوارفارين مع المضادات الحيوية؟",
    "Can I take Brufen with Concor?",
    "Nexium vs Controloc side effects",
]


@pytest.mark.parametrize("query", LEAKAGE_QUERIES)
def test_strict_metadata_filter_has_zero_cross_drug_leakage(analyzer, retriever, query: str) -> None:
    a = analyzer.analyze(query)
    results = retriever.retrieve(a, top_k=10)
    assert a.drugs and results
    assert {r.chunk.drug_generic for r in results} <= set(a.drugs), [r.chunk.chunk_id for r in results]


def test_retrieval_returns_scores_and_full_metadata(analyzer, retriever) -> None:
    results = retriever.retrieve(analyzer.analyze("What is the dose of Cataflam?"))
    d = results[0].to_dict()
    for key in ("drug_generic", "brand_names", "section", "source_file", "source_type", "chunk_id", "score", "text"):
        assert key in d
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)
    assert results[0].chunk.section == "dosage_and_administration"


@pytest.mark.parametrize("query,drugs", [
    ("Can I take Brufen with Concor?", {"ibuprofen", "bisoprolol"}),
    ("هل يمكن أخذ الكونكور مع الجلوكوفاج؟", {"bisoprolol", "metformin"}),
    ("warfarin and aspirin together", {"warfarin", "aspirin"}),
])
def test_interaction_retrieval_covers_each_drug_with_priority_sections(analyzer, retriever, query, drugs) -> None:
    results = retriever.retrieve(analyzer.analyze(query), top_k=8)
    assert {r.chunk.drug_generic for r in results} == drugs
    priority = [r for r in results if r.chunk.section in INTERACTION_SECTIONS]
    assert len(priority) >= 0.75 * len(results)
    for d in drugs:  # every drug contributes its interaction/warning chunks near the top
        assert any(r.chunk.drug_generic == d for r in results[:4])


def test_interaction_boosts_chunks_mentioning_the_other_drug(analyzer, retriever) -> None:
    results = retriever.retrieve(analyzer.analyze("Can I take Brufen with Concor?"), top_k=8)
    ibu = [r for r in results if r.chunk.drug_generic == "ibuprofen"]
    assert re.search(r"antihypertensive|beta-block|blood pressure", ibu[0].chunk.text, re.I), ibu[0].chunk.text[:200]


def test_global_search_when_no_drug_detected(analyzer, retriever) -> None:
    results = retriever.retrieve(analyzer.analyze("medicine for high blood pressure"), top_k=5)
    assert len({r.chunk.drug_generic for r in results}) >= 2


def test_no_retrieval_for_guardrailed_intents(analyzer, retriever) -> None:
    assert retriever.retrieve(analyzer.analyze("I have a fever, what should I take?")) == []
    assert retriever.retrieve(analyzer.analyze("What is the capital of France?")) == []


# ----------------------------------------------------------------------------- engine: grounding & citations

def test_grounded_answer_returns_structured_citations(index) -> None:
    llm = FakeLLM({"found": True, "answer": "The usual dose is X [S1][S2].", "used_sources": ["S1", "S2"]})
    r = make_engine(index, llm).ask("What is the dose of Cataflam?")
    assert r.found and r.intent == "leaflet_query" and r.language == "en"
    assert [c.source_id for c in r.citations] == ["S1", "S2"]
    for c in r.citations:
        assert c.drug_generic == "diclofenac" and c.source_type == "openFDA"
        assert c.section in ("dosage_and_administration", "warnings_and_precautions", "indications_and_usage")
        assert c.excerpt.rstrip(" …") in index.chunks[c.chunk_id].text
    assert {d for d, _ in prompt_sources(llm)} == {"diclofenac"}   # the LLM only ever sees diclofenac chunks
    assert "Use only facts written in the SOURCES" in llm.calls[0]["system"]
    assert llm.last_prompt.rstrip().endswith("If the sources contain nothing related to the question, set found=false.")
    assert "English" in llm.calls[0]["system"]


def test_answer_language_follows_user_language(index) -> None:
    llm = FakeLLM()
    make_engine(index, llm).ask("ما هي جرعة الكتافلام؟")
    assert "Arabic" in llm.calls[0]["system"]


def test_unsupported_claim_is_replaced_by_not_found(index) -> None:
    llm = FakeLLM({"found": True, "answer": "It is blue.", "used_sources": []})
    r = make_engine(index, llm).ask("What color is the Cataflam box?")
    assert not r.found and not r.citations
    assert "couldn't find" in r.answer and "diclofenac" in r.answer


def test_invalid_source_ids_are_dropped(index) -> None:
    llm = FakeLLM({"found": True, "answer": "Fact [S1] and invented [S99].", "used_sources": ["S1", "S99"]})
    r = make_engine(index, llm).ask("What is the dose of Cataflam?")
    assert [c.source_id for c in r.citations] == ["S1"]


@pytest.mark.parametrize("raw,clean", [
    ("Dose is 500 mg [S1, S2].", "Dose is 500 mg [S1][S2]."),
    ("Dose (S2) and [s 1] and 【S1】", "Dose [S2] and [S1] and [S1]"),
    ("الجرعة 500 مجم [S١، S٢].", "الجرعة 500 مجم [S1][S2]."),
    ("A [Source 2]; B [S1; S2]", "A [S2]; B [S1][S2]"),
    ("Real [S1] and invented [S99] .", "Real [S1] and invented."),
    ("Ages 2 [to] 12 and [1] footnote", "Ages 2 [to] 12 and [1] footnote"),     # not citations: untouched
])
def test_citation_spellings_from_small_models_are_normalised(raw: str, clean: str) -> None:
    assert normalize_citations(raw, {"S1", "S2", "S3"}) == clean


def test_cjk_leakage_is_removed() -> None:
    assert strip_foreign_script("الجرعة 是 500 mg [S1]") == "الجرعة 500 mg [S1]"
    assert strip_foreign_script("Dose 500 mg") == "Dose 500 mg"


def test_messy_local_model_citations_become_verified_markers(index) -> None:
    llm = FakeLLM({"found": True, "answer": "الجرعة المعتادة 50 مجم (S1)، ولا تتجاوز 150 مجم [S2, S7] 的.",
                   "used_sources": ["S1", "[S2]", "S7"]})
    r = make_engine(index, llm).ask("ما هي جرعة الكتافلام؟")
    assert r.found and "[S1]" in r.answer and "[S2]" in r.answer and "S7" not in r.answer and "的" not in r.answer
    assert [c.source_id for c in r.citations] == ["S1", "S2"]


def test_answer_without_inline_markers_gets_them_from_used_sources(index) -> None:
    llm = FakeLLM({"found": True, "answer": "The usual adult dose is 50 mg.", "used_sources": ["S2"]})
    r = make_engine(index, llm).ask("What is the dose of Cataflam?")
    assert r.found and r.answer.endswith("[S2]") and [c.source_id for c in r.citations] == ["S2"]


def test_arabic_question_ends_with_arabic_instructions(index) -> None:
    llm = FakeLLM({"found": True, "answer": "الجرعة [S1].", "used_sources": ["S1"]})
    make_engine(index, llm).ask("ما هي جرعة الكتافلام؟")
    assert llm.last_prompt.rstrip().endswith("فاجعل found=false.") and "[S1]" in llm.last_prompt


def test_english_answer_to_arabic_question_is_regenerated_in_arabic(index) -> None:
    replies = iter([{"found": True, "answer": "The usual adult dose is 50 mg [S1].", "used_sources": ["S1"]},
                    {"found": True, "answer": "الجرعة المعتادة للبالغين 50 مجم [S1].", "used_sources": ["S1"]}])
    llm = FakeLLM(lambda system, parts, schema: next(replies))
    r = make_engine(index, llm).ask("ما هي جرعة الكتافلام؟")
    assert len(llm.calls) == 2 and "باللغة العربية فقط" in llm.last_prompt
    assert r.found and r.answer.startswith("الجرعة المعتادة") and r.language == "ar"


def test_arabic_answer_is_not_regenerated(index) -> None:
    llm = FakeLLM({"found": True, "answer": "الجرعة 50 mg [S1].", "used_sources": ["S1"]})
    make_engine(index, llm).ask("ما هي جرعة الكتافلام؟")
    assert len(llm.calls) == 1


def test_model_not_found_answer_is_passed_through(index) -> None:
    llm = FakeLLM({"found": False, "answer": "لم أجد هذه المعلومة في نشرة ديكلوفيناك.", "used_sources": []})
    r = make_engine(index, llm).ask("ما لون علبة الكتافلام؟")
    assert not r.found and r.language == "ar" and contains_arabic(r.answer)


def test_llm_failure_degrades_gracefully(index) -> None:
    from src.rag.llm import LLMError

    def boom(*_: object) -> dict:
        raise LLMError("down")

    r = make_engine(index, FakeLLM(boom)).ask("What is the dose of Cataflam?")
    assert not r.found and "unavailable" in r.answer


def test_interaction_prompt_contains_both_drugs_only(index) -> None:
    llm = FakeLLM()
    r = make_engine(index, llm).ask("Can I take Brufen with Concor?")
    assert r.intent == "interaction_query"
    assert {d for d, _ in prompt_sources(llm)} == {"ibuprofen", "bisoprolol"}
    assert "using these drugs together" in llm.last_prompt


def test_lantus_strength_caveat(index) -> None:
    llm = FakeLLM()
    r = make_engine(index, llm).ask("What is the starting dose of Lantus?")
    assert r.drugs == ["insulin_glargine"]
    assert r.notes and "U-100" in r.notes[0] and "U-300" in r.notes[0]
    assert "PRODUCT NOTE" in llm.last_prompt and "not interchangeable" in llm.last_prompt
    ar = make_engine(index, FakeLLM()).ask("ما هي جرعة لانتوس؟")
    assert contains_arabic(ar.notes[0])


# ----------------------------------------------------------------------------- engine: guardrails

@pytest.mark.parametrize("query,lang", [
    ("I have a headache and fever, what medicine should I take?", "en"),
    ("عندي صداع وحرارة، ايه الدواء اللي اخده؟", "ar"),
    ("Can you diagnose what I have?", "en"),
])
def test_unsafe_diagnosis_is_refused_without_calling_the_llm(index, query: str, lang: str) -> None:
    llm = FakeLLM()
    r = make_engine(index, llm).ask(query)
    assert r.intent == "unsafe_diagnosis" and not r.found and not r.citations
    assert llm.calls == []
    assert r.language == lang
    if lang == "ar":
        assert contains_arabic(r.answer) and "الطبيب أو الصيدلي" in r.answer
    else:
        assert "doctor or pharmacist" in r.answer and "drug-leaflet information assistant" in r.answer


def test_red_flag_adds_emergency_advice(index) -> None:
    r = make_engine(index).ask("I have chest pain, what medicine should I take?")
    assert "emergency" in r.answer and "123" in r.answer
    r_ar = make_engine(index).ask("عندي ألم في الصدر، اخد ايه؟")
    assert "123" in r_ar.answer and contains_arabic(r_ar.answer)


@pytest.mark.parametrize("query,lang", [("What is the capital of France?", "en"), ("مين كسب ماتش امبارح؟", "ar")])
def test_out_of_scope_is_steered_back(index, query: str, lang: str) -> None:
    llm = FakeLLM()
    r = make_engine(index, llm).ask(query)
    assert r.intent == "out_of_scope" and llm.calls == [] and r.language == lang
    assert ("drug-leaflet" in r.answer) if lang == "en" else ("نشرات الأدوية" in r.answer)


# ----------------------------------------------------------------------------- engine: memory

def test_multi_turn_follow_up_carries_drug(index) -> None:
    llm = FakeLLM()
    engine = make_engine(index, llm)
    first = engine.ask("What is Cataflam used for?", session_id="u1")
    assert first.drugs == ["diclofenac"]

    second = engine.ask("هل آمن في الحمل؟", session_id="u1")
    assert second.carried_over and second.drugs == ["diclofenac"]
    assert second.language == "ar" and "pregnancy_and_lactation" in second.sections
    sources = prompt_sources(llm)
    assert {d for d, _ in sources} == {"diclofenac"}
    assert "pregnancy_and_lactation" in {s for _, s in sources[:3]}
    assert "RECENT CONVERSATION" in llm.last_prompt and "Cataflam" in llm.last_prompt

    third = engine.ask("What about Nexium?", session_id="u1")   # explicit topic switch
    assert third.drugs == ["esomeprazole"] and not third.carried_over

    other_session = engine.ask("هل آمن في الحمل؟", session_id="u2")   # sessions are isolated
    assert not other_session.carried_over and other_session.drugs == []


def test_memory_keeps_last_five_turns() -> None:
    mem = ConversationMemory(max_turns=5)
    for i in range(8):
        mem.add("s", Turn(f"q{i}", "a", ("ibuprofen",) if i == 7 else (), "leaflet_query", "en"))
    hist = mem.history("s")
    assert len(hist) == 5 and hist[0].user == "q3"
    assert mem.last_drugs("s") == ["ibuprofen"]


# ----------------------------------------------------------------------------- live LLM smoke checks (local Ollama)

@pytest.mark.live
def test_live_llm_grounded_answer_english(index, live_llm) -> None:
    r = PharmaLensEngine(index=index, llm=live_llm).ask("What is the maximum daily dose of Panadol for adults?")
    if r.error == "quota_exhausted":
        pytest.skip("Gemini free-tier quota exhausted for all configured models")
    assert r.found, r.answer
    assert r.citations and all(c.drug_generic == "acetaminophen" for c in r.citations)
    assert re.search(r"\d", r.answer) and "[S" in r.answer


@pytest.mark.live
def test_live_llm_interaction_answer_arabic(index, live_llm) -> None:
    r = PharmaLensEngine(index=index, llm=live_llm).ask("هل يمكن أخذ البروفين مع الكونكور؟")
    if r.error == "quota_exhausted":
        pytest.skip("Gemini free-tier quota exhausted for all configured models")
    assert r.intent == "interaction_query" and r.language == "ar"
    assert contains_arabic(r.answer)
    assert r.citations and {c.drug_generic for c in r.citations} <= {"ibuprofen", "bisoprolol"}


# ----------------------------------------------------------------------------- Gemini client resilience (offline)

class _FakeModels:
    def __init__(self, script: dict[str, list]) -> None:
        self.script = script          # model -> list of exceptions / JSON strings, consumed in order
        self.calls: list[tuple[str, object]] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, config.thinking_config))
        item = self.script[model].pop(0)
        if isinstance(item, Exception):
            raise item
        return type("Resp", (), {"text": item})()


def _quota_429(delay: str, per_day: bool = True) -> Exception:
    from google.genai import errors
    message = "Generate content requests per day limit" if per_day else "Requests per minute limit"
    return errors.ClientError(429, {"error": {"code": 429, "message": message,
                                              "status": "RESOURCE_EXHAUSTED",
                                              "details": [{"retryDelay": delay}]}})


def _client(monkeypatch, script: dict[str, list], models: list[str]):
    from src.rag import gemini_client as llm_mod

    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm_mod.GeminiClient, "_exhausted_until", {})
    c = llm_mod.GeminiClient(api_key="test", model=models[0], fallback_models=models[1:])
    fake = _FakeModels(script)
    c._client = type("C", (), {"models": fake})()
    return c, fake


def test_gemini_falls_back_when_daily_quota_is_exhausted(monkeypatch) -> None:
    c, fake = _client(monkeypatch, {"primary": [_quota_429("24897s")], "backup": ['{"ok": true}']},
                      ["primary", "backup"])
    assert c.generate_json("sys", ["hi"], {}) == {"ok": True}
    assert [m for m, _ in fake.calls] == ["primary", "backup"]     # no slow retries on a daily quota
    assert c.model == "backup"                                     # primary stays blocked afterwards


def test_gemini_raises_quota_error_when_all_models_exhausted(monkeypatch) -> None:
    from src.rag.llm import LLMQuotaError

    c, _ = _client(monkeypatch, {"a": [_quota_429("9000s")], "b": [_quota_429("9000s")]}, ["a", "b"])
    with pytest.raises(LLMQuotaError):
        c.generate_json("sys", ["hi"], {})


def test_gemini_retries_short_rate_limit_and_unsupported_thinking(monkeypatch) -> None:
    from google.genai import errors

    bad_arg = errors.ClientError(400, {"error": {"code": 400, "message": "invalid argument", "status": "INVALID_ARGUMENT"}})
    c, fake = _client(monkeypatch, {"m": [bad_arg, _quota_429("5s", per_day=False), '{"ok": 1}']}, ["m"])
    assert c.generate_json("sys", ["hi"], {}) == {"ok": 1}
    assert fake.calls[0][1].thinking_budget == 0 and fake.calls[1][1].thinking_level is not None
    assert c._thinking_idx["m"] == 1                                # remembered for the next call


def _overloaded_503() -> Exception:
    from google.genai import errors
    return errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE",
                                              "message": "This model is currently experiencing high demand."}})


def test_gemini_overloaded_model_hands_over_to_the_fallback(monkeypatch) -> None:
    c, fake = _client(monkeypatch, {"primary": [_overloaded_503()] * 4, "backup": ['{"ok": true}']},
                      ["primary", "backup"])
    assert c.generate_json("sys", ["hi"], {}) == {"ok": True}
    assert [m for m, _ in fake.calls] == ["primary"] * 4 + ["backup"]
    assert c.model == "primary"                                    # overload is temporary: primary is not blocked


def test_gemini_overload_raises_unavailable_without_a_final_wasted_sleep(monkeypatch) -> None:
    from src.rag import gemini_client as llm_mod
    from src.rag.llm import LLMQuotaError, LLMUnavailableError

    c, fake = _client(monkeypatch, {"m": [_overloaded_503()] * 4}, ["m"])
    sleeps: list[float] = []
    monkeypatch.setattr(llm_mod.time, "sleep", sleeps.append)
    with pytest.raises(LLMUnavailableError) as exc:
        c.generate_json("sys", ["hi"], {})
    assert not isinstance(exc.value, LLMQuotaError)
    assert len(fake.calls) == 4 and len(sleeps) == 3               # no sleep after the last attempt
    assert all(1.0 <= a < b for a, b in zip(sleeps, sleeps[1:]))   # exponential backoff


def test_gemini_quota_on_primary_and_overload_on_fallback_is_reported_as_temporary(monkeypatch) -> None:
    from src.rag.llm import LLMUnavailableError

    c, _ = _client(monkeypatch, {"primary": [_quota_429("24897s")], "backup": [_overloaded_503()] * 4},
                   ["primary", "backup"])
    with pytest.raises(LLMUnavailableError):
        c.generate_json("sys", ["hi"], {})


def test_gemini_non_transient_error_is_not_retried(monkeypatch) -> None:
    from google.genai import errors

    from src.rag.llm import LLMError, LLMUnavailableError

    denied = errors.ClientError(403, {"error": {"code": 403, "message": "API key invalid", "status": "PERMISSION_DENIED"}})
    c, fake = _client(monkeypatch, {"m": [denied]}, ["m"])
    with pytest.raises(LLMError) as exc:
        c.generate_json("sys", ["hi"], {})
    assert not isinstance(exc.value, LLMUnavailableError) and len(fake.calls) == 1


def test_engine_reports_quota_exhaustion(index) -> None:
    from src.rag.llm import LLMQuotaError

    def quota(*_: object) -> dict:
        raise LLMQuotaError("all models exhausted")

    r = make_engine(index, FakeLLM(quota)).ask("What is the dose of Cataflam?")
    assert r.error == "quota_exhausted" and not r.found and "usage limit" in r.answer


def test_empty_label_cross_references_are_removed() -> None:
    from src.text_utils import clean_leaflet_text, strip_empty_refs

    raw = "Anaphylactic reactions [see Warnings and Precautions ( )] and diarrhea [see Clinical Studies (  )] ."
    assert strip_empty_refs(raw) == "Anaphylactic reactions [see Warnings and Precautions] and diarrhea [see Clinical Studies] ."
    assert "( )" not in clean_leaflet_text(raw) and strip_empty_refs("dose (500 mg)") == "dose (500 mg)"


def test_citation_excerpts_and_prompt_have_no_empty_references(index) -> None:
    llm = FakeLLM({"found": True, "answer": "Diarrhea [S1].", "used_sources": ["S1"]})
    r = make_engine(index, llm).ask("What are the side effects of Augmentin?")
    assert "( )" not in llm.last_prompt
    assert all("( )" not in c.excerpt for c in r.citations)


@pytest.mark.parametrize("answer,expected", [
    ("الدواء يُعتبر آمنًا أثناء الحمل، لكن يجب تجنب استخدامه بعد 30 أسبوعًا [S1].", "يجب تجنب استخدامه بعد 30 أسبوعًا [S1]."),
    ("Diclofenac is considered safe in pregnancy. Avoid use from 30 weeks [S1].", "Avoid use from 30 weeks [S1]."),
    ("Diclofenac is not safe after 30 weeks [S1].", "Diclofenac is not safe after 30 weeks [S1]."),
    ("الدواء غير آمن بعد 30 أسبوعًا [S1].", "الدواء غير آمن بعد 30 أسبوعًا [S1]."),
])
def test_unsupported_safe_claims_are_removed(answer: str, expected: str) -> None:
    from src.rag.engine import remove_unsupported_safety_claims

    sources = ["Avoid use of NSAIDs in pregnant women at about 30 weeks gestation and later."]
    assert remove_unsupported_safety_claims(answer, sources) == expected


def test_safe_claim_backed_by_a_source_is_kept() -> None:
    from src.rag.engine import remove_unsupported_safety_claims

    assert remove_unsupported_safety_claims("Safe in adults [S1].", ["It is safe in adults."]) == "Safe in adults [S1]."


def test_engine_strips_an_echoed_safety_claim(index) -> None:
    llm = FakeLLM({"found": True, "answer": "الدواء يُعتبر آمنًا أثناء الحمل، لكن يجب تجنب استخدامه بعد 30 أسبوعًا [S1].",
                   "used_sources": ["S1"]})
    r = make_engine(index, llm).ask("هل كتافلام آمن أثناء الحمل؟")
    assert r.found and "آمن" not in r.answer and r.answer.startswith("يجب تجنب")


def test_empty_brackets_written_by_the_model_are_removed(index) -> None:
    llm = FakeLLM({"found": True, "answer": "قد يسبب انغلاق القناة الشريانية () عند الجنين [S1].", "used_sources": ["S1"]})
    r = make_engine(index, llm).ask("هل كتافلام آمن أثناء الحمل؟")
    assert "()" not in r.answer and r.answer.startswith("قد يسبب انغلاق القناة الشريانية عند الجنين")


# ----------------------------------------------------------------------------- drug switch, bare names, Arabic pass

class TranslatingLLM(FakeLLM):
    """A local model that answers in English and translates on request (generate_text)."""

    def __init__(self, reply: dict, translation: str) -> None:
        super().__init__(reply)
        self.translation = translation
        self.translations: list[tuple[str, str]] = []

    def generate_text(self, system: str, text: str, max_tokens: int = 500) -> str:
        self.translations.append((system, text))
        return self.translation


def test_switching_drug_drops_the_previous_drugs_history(index) -> None:
    llm = FakeLLM({"found": True, "answer": "Take 400 mg every 4 to 6 hours [S1].", "used_sources": ["S1"]})
    engine = make_engine(index, llm)
    engine.ask("What is the dose of Brufen with aspirin?", session_id="switch")
    engine.ask("زيلوريك", session_id="switch")
    prompt = llm.last_prompt
    assert "RECENT CONVERSATION" not in prompt and "Brufen" not in prompt and "400 mg" not in prompt
    assert {d for d, _ in prompt_sources(llm)} == {"allopurinol"}


def test_follow_up_about_the_same_drug_keeps_history(index) -> None:
    llm = FakeLLM({"found": True, "answer": "Usual dose 300 mg [S1].", "used_sources": ["S1"]})
    engine = make_engine(index, llm)
    engine.ask("What is the dose of Zyloric?", session_id="same")
    engine.ask("And its side effects?", session_id="same")
    assert "RECENT CONVERSATION" in llm.last_prompt and "What is the dose of Zyloric?" in llm.last_prompt
    engine.ask("Zyloric side effects in pregnancy?", session_id="same")  # names the same drug again
    assert "RECENT CONVERSATION" in llm.last_prompt


@pytest.mark.parametrize("query,generic", [("زيلوريك", "allopurinol"), ("Panadol", "acetaminophen"),
                                           ("ما هو زيلوريك؟", "allopurinol")])
def test_bare_drug_name_targets_an_indications_overview(analyzer, retriever, query: str, generic: str) -> None:
    a = analyzer.analyze(query)
    assert a.drugs == [generic] and a.overview and a.sections[0] == "indications_and_usage"
    results = retriever.retrieve(a, top_k=3)
    assert [r.chunk.section for r in results] == ["indications_and_usage", "dosage_and_administration",
                                                  "warnings_and_precautions"]
    assert all(r.chunk.drug_generic == generic for r in results)


def test_a_real_question_is_not_an_overview(analyzer) -> None:
    for q in ("زيلوريك جرعة", "What is the dose of Panadol?", "Can I take Brufen with Concor?"):
        assert not analyzer.analyze(q).overview, q


def test_bare_drug_name_prompt_asks_for_an_overview(index) -> None:
    llm = FakeLLM({"found": True, "answer": "يستخدم لعلاج النقرس [S1].", "used_sources": ["S1"]})
    make_engine(index, llm).ask("زيلوريك")
    assert "only the drug name" in llm.last_prompt and prompt_sources(llm)[0] == ("allopurinol", "indications_and_usage")


class FakeTranslator:
    name = "fake"

    def __init__(self, arabic: str | None = None) -> None:
        self.arabic = arabic
        self.seen: list[str] = []

    def to_arabic(self, text: str) -> str:
        from src.rag.translation import TranslationError

        self.seen.append(text)
        if self.arabic is None:
            raise TranslationError("offline")
        return self.arabic


def english_first_engine(index, translator: FakeTranslator, answer: str = "Allopurinol is used to treat gout [S1]."):
    llm = FakeLLM({"found": True, "answer": answer, "used_sources": ["S1"]})
    engine = PharmaLensEngine(index=index, llm=llm, memory=ConversationMemory(5), translator=translator)
    return engine, llm


def test_local_model_answers_arabic_questions_in_english_then_translates(index) -> None:
    translator = FakeTranslator("يُستخدم ألوبيورينول لعلاج النقرس [S1].")
    engine, llm = english_first_engine(index, translator)
    r = engine.ask("زيلوريك")
    assert "in English" in llm.calls[0]["system"] and "Answer the USER QUESTION in English" in llm.last_prompt
    assert "USER QUESTION (Arabic): زيلوريك" in llm.last_prompt         # the model still sees the Arabic question
    assert translator.seen == ["Allopurinol is used to treat gout [S1]."]
    assert r.answer == "يُستخدم ألوبيورينول لعلاج النقرس [S1]." and r.language == "ar" and r.found
    assert [c.source_id for c in r.citations] == ["S1"]


def test_translation_failure_keeps_the_accurate_english_answer(index) -> None:
    engine, _ = english_first_engine(index, FakeTranslator(None))
    r = engine.ask("زيلوريك")
    assert r.answer == "Allopurinol is used to treat gout [S1]." and r.found and r.citations


def test_english_questions_are_never_translated(index) -> None:
    translator = FakeTranslator("unused")
    english_first_engine(index, translator)[0].ask("What is Zyloric used for?")
    assert translator.seen == []


def test_safety_guard_still_checks_the_translated_answer(index) -> None:
    translator = FakeTranslator("الدواء آمن أثناء الحمل، لكن يجب تجنبه بعد 30 أسبوعًا [S1].")
    engine, _ = english_first_engine(index, translator, "Avoid use from 30 weeks [S1].")
    r = engine.ask("هل كتافلام آمن أثناء الحمل؟")
    assert "آمن" not in r.answer and r.answer.startswith("يجب تجنبه")


def test_without_a_translator_the_local_model_translates_with_the_glossary(index) -> None:
    llm = TranslatingLLM({"found": True, "answer": "Allopurinol is used to treat gout [S1]. Usual dose is 300 mg [S2].",
                          "used_sources": ["S1", "S2"]},
                         translation="يُستخدم ألوبيورينول لعلاج النقرس\nالجرعة المعتادة 300 مجم")
    r = make_engine(index, llm).ask("زيلوريك")
    system, text = llm.translations[0]
    assert "caplets = أقراص" in system and text == "Allopurinol is used to treat gout\nUsual dose is 300 mg"
    assert r.answer == "يُستخدم ألوبيورينول لعلاج النقرس [S1]. الجرعة المعتادة 300 مجم [S2]."
    assert [c.source_id for c in r.citations] == ["S1", "S2"]


def test_leaked_scripts_in_a_translation_keep_the_english_answer(index) -> None:
    llm = TranslatingLLM({"found": True, "answer": "Usual adult dose is 300 mg [S1].", "used_sources": ["S1"]},
                         translation="剂量 usual للبالغين هو 300 ملغ يوميا")
    assert make_engine(index, llm).ask("زيلوريك").answer == "Usual adult dose is 300 mg [S1]."


def test_arabic_answers_are_not_translated(index) -> None:
    llm = TranslatingLLM({"found": True, "answer": "يُستخدم Zyloric لعلاج النقرس [S1].", "used_sources": ["S1"]},
                         translation="unused")
    make_engine(index, llm).ask("زيلوريك")
    assert llm.translations == []


def test_pregnancy_question_ranks_the_section_risk_summary_first(analyzer, retriever) -> None:
    for q in ("هل كتافلام آمن أثناء الحمل؟", "Is Cataflam safe during pregnancy?"):
        top = retriever.retrieve(analyzer.analyze(q), top_k=3)
        assert top[0].chunk.chunk_id == "diclofenac::pregnancy_and_lactation::000", q
        assert "30 weeks" in top[0].chunk.text
