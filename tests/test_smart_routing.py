"""Smart follow-ups, interaction carry-over, cross-lingual search, short grounded context."""
from __future__ import annotations

import pytest
from conftest import FakeLLM

from src.rag.context import focus_terms, remove_unsupported_doses, trim_source
from src.rag.engine import PharmaLensEngine
from src.rag.memory import ConversationMemory
from src.rag.query_analyzer import Intent, QueryAnalyzer
from src.rag.retriever import Retriever, diverse, search_queries
from src.rag.translation import OnlineAnswerTranslator, QueryTranslator, TranslationError


@pytest.fixture(scope="module")
def analyzer(index) -> QueryAnalyzer:
    return QueryAnalyzer(index.resolver)


@pytest.fixture(scope="module")
def retriever(index) -> Retriever:
    return Retriever(index, top_k=4)


# ----------------------------------------------------------------------------- (a) smart default follow-up

@pytest.mark.parametrize("query", [
    "ينفع أسوق عربية بعده؟",            # driving, Egyptian dialect
    "ينفع آخده على معدة فاضية؟",         # empty stomach
    "هل مناسي للحوامل؟",                # pregnancy, with a typo (مناسب)
    "طفل 8 سنين ياخد قد إيه؟",           # a child's dose
    "لو نسيت جرعة أعمل إيه؟",            # missed dose
    "هل ممكن آخده مع الأكل؟",            # with food: a follow-up, not an interaction
    "is it ok for kidney patients?",
    "can i drink alchol with it",       # typo
])
def test_follow_up_without_a_drug_name_continues_with_the_active_drug(analyzer, query: str) -> None:
    a = analyzer.analyze(query, context_drugs=["cetirizine"])
    assert a.intent is Intent.LEAFLET and a.drugs == ["cetirizine"] and a.carried_over, query


@pytest.mark.parametrize("query", [
    "الجو حلو النهارده؟", "مين هيكسب الماتش؟", "شكرا", "ازيك عامل ايه", "tell me a joke",
    "write python code", "what's the weather tomorrow?", "who will win the election?",
])
def test_off_topic_messages_never_inherit_the_drug(analyzer, query: str) -> None:
    a = analyzer.analyze(query, context_drugs=["cetirizine"])
    assert a.intent is Intent.OUT_OF_SCOPE and a.drugs == [], query


@pytest.mark.parametrize("query", [
    "عندي صداع آخد ايه؟", "هل عندي حساسية؟", "عندي ألم في صدري", "what should I take for a fever?",
])
def test_safety_is_checked_before_any_carry_over(analyzer, query: str) -> None:
    a = analyzer.analyze(query, context_drugs=["cetirizine"])
    assert a.intent is Intent.UNSAFE and a.drugs == [], query


def test_off_topic_words_are_whole_words_only(analyzer) -> None:
    # "code" must not catch "codeine", "الجو" must not catch "الجوع"
    assert analyzer.analyze("does it cause hunger like codeine?", context_drugs=["cetirizine"]).drugs == ["cetirizine"]
    assert analyzer.analyze("هل يسبب الجوع؟", context_drugs=["cetirizine"]).drugs == ["cetirizine"]


def test_follow_up_keeps_the_uploaded_leaflet_priority(analyzer) -> None:
    a = analyzer.analyze("هل مناسي للحوامل؟", context_drugs=["acetaminophen"], context_uploads=["abc123"])
    assert a.drugs == ["acetaminophen"] and a.upload_ids == ["abc123"]


# ----------------------------------------------------------------------------- (b) interaction carry-over

@pytest.mark.parametrize("query,new", [
    ("ينفع آخده مع بنادول؟", "acetaminophen"),
    ("ينفع آخده مع بروفين؟", "ibuprofen"),
    ("can I take it with ibuprofen?", "ibuprofen"),
    ("هل يتعارض مع البروفين؟", "ibuprofen"),
    ("زيرتك وبروفين", "ibuprofen"),
])
def test_one_new_drug_with_an_interaction_cue_combines_with_the_active_drug(analyzer, query: str, new: str) -> None:
    a = analyzer.analyze(query, context_drugs=["cetirizine"])
    assert a.intent is Intent.INTERACTION and set(a.drugs) == {"cetirizine", new}, query


def test_a_new_standalone_drug_is_a_switch_not_an_interaction(analyzer) -> None:
    a = analyzer.analyze("زيلوريك", context_drugs=["ibuprofen"])
    assert a.drugs == ["allopurinol"] and a.intent is Intent.LEAFLET and not a.carried_over


def test_interaction_follow_up_end_to_end(index) -> None:
    llm = FakeLLM({"found": True, "verdict": "Use caution",
                   "answer": "Ibuprofen may interfere with the antiplatelet effect of aspirin [S1].", "used_sources": ["S1"]})
    engine = PharmaLensEngine(index=index, llm=llm, memory=ConversationMemory(5))
    engine.ask("بروفين", session_id="ix")
    r = engine.ask("ينفع آخده مع أسبرين؟", session_id="ix")
    assert r.intent == "interaction_query" and set(r.drugs) == {"ibuprofen", "aspirin"}
    seen = {line.split("drug=")[1].split(" ")[0] for line in llm.last_prompt.splitlines() if "] drug=" in line}
    assert seen == {"ibuprofen", "aspirin"}                        # both leaflets reach the model
    assert "RECENT CONVERSATION" in llm.last_prompt                 # the ibuprofen turn stays as context
    assert r.answer.startswith("Use caution. Ibuprofen may interfere")


def test_drugs_whose_leaflets_never_mention_each_other_are_answered_without_the_model(index) -> None:
    llm = FakeLLM({"found": True, "answer": "Unrelated ACE inhibitor text [S1].", "used_sources": ["S1"]})
    engine = PharmaLensEngine(index=index, llm=llm, memory=ConversationMemory(5))
    engine.ask("زيرتك", session_id="none")
    calls_before = len(llm.calls)
    r = engine.ask("ينفع آخده مع بروفين؟", session_id="none")
    assert len(llm.calls) == calls_before                          # no model call: instant and cannot invent
    assert r.intent == "interaction_query" and r.found and "لا تذكر نشرتا cetirizine وibuprofen" in r.answer
    assert {c.drug_generic for c in r.citations} == {"cetirizine", "ibuprofen"} and r.answer.endswith("[S1][S2]")
    assert "ACE" not in r.answer


def test_real_interactions_are_detected_through_names_and_drug_classes(retriever) -> None:
    assert retriever.leaflets_mention_each_other(["ibuprofen", "aspirin"])
    assert retriever.leaflets_mention_each_other(["bisoprolol", "ibuprofen"])       # via "NSAID" class terms
    assert not retriever.leaflets_mention_each_other(["cetirizine", "ibuprofen"])


def test_switching_drug_still_drops_history(index) -> None:
    llm = FakeLLM({"found": True, "answer": "Take 400 mg [S1].", "used_sources": ["S1"]})
    engine = PharmaLensEngine(index=index, llm=llm, memory=ConversationMemory(5))
    engine.ask("ما هي جرعة بروفين؟", session_id="sw")
    engine.ask("زيلوريك", session_id="sw")
    assert "RECENT CONVERSATION" not in llm.last_prompt and "بروفين" not in llm.last_prompt


# ----------------------------------------------------------------------------- (c) cross-lingual retrieval

class FakeBackend(OnlineAnswerTranslator):
    def __init__(self, reply: str | None) -> None:
        def fn(text: str, source: str, target: str) -> str:
            self.calls.append((text, source, target))
            if reply is None:
                raise ConnectionError("offline")
            return reply

        self.calls: list[tuple[str, str, str]] = []
        super().__init__("fake", fn, timeout_s=2, cooldown_s=60)


def test_query_translator_translates_caches_and_falls_back_offline() -> None:
    backend = FakeBackend("Can I drive a car after it?")
    qt = QueryTranslator([backend])
    assert qt.to_english("ينفع أسوق عربية بعده؟") == "Can I drive a car after it?"
    assert qt.to_english("ينفع أسوق عربية بعده؟") == "Can I drive a car after it?"
    assert backend.calls == [("ينفع أسوق عربية بعده؟", "ar", "en")]   # second call came from the cache
    assert QueryTranslator([FakeBackend(None)]).to_english("هل مناسي للحوامل؟") == ""
    assert QueryTranslator([FakeBackend("هل هو مناسب")]).to_english("هل مناسي للحوامل؟") == ""  # not English


def test_english_translation_finds_the_driving_warning(analyzer, retriever) -> None:
    a = analyzer.analyze("ينفع أسوق عربية بعده؟", context_drugs=["cetirizine"])
    a.query_en = "Can I drive a car after it?"
    dense, sparse = search_queries(a)
    assert dense[0].startswith("Can I drive a car after it?") and dense[1].startswith("ينفع") and "drive" in sparse
    top = retriever.retrieve(a)
    assert all(r.chunk.drug_generic == "cetirizine" for r in top)   # still strictly one drug
    assert any("driving" in r.chunk.text.lower() for r in top)


def test_offline_search_uses_the_arabic_question_alone(analyzer, retriever) -> None:
    a = analyzer.analyze("ينفع أسوق عربية بعده؟", context_drugs=["cetirizine"])
    assert search_queries(a) == ([a.dense_query], a.sparse_query)
    assert retriever.retrieve(a) and all(r.chunk.drug_generic == "cetirizine" for r in retriever.retrieve(a))


def test_engine_translates_the_question_and_shows_it_to_the_model(index) -> None:
    llm = FakeLLM({"found": True, "answer": "يجب الحذر [S1].", "used_sources": ["S1"]})
    engine = PharmaLensEngine(index=index, llm=llm, memory=ConversationMemory(5),
                              query_translator=QueryTranslator([FakeBackend("Can I drive a car after it?")]))
    engine.ask("زيرتك", session_id="q")
    engine.ask("ينفع أسوق عربية بعده؟", session_id="q")
    assert "USER QUESTION IN ENGLISH: Can I drive a car after it?" in llm.last_prompt
    assert "driving" in llm.last_prompt.lower()


def test_engine_answers_offline_without_the_translation(index) -> None:
    llm = FakeLLM({"found": True, "answer": "يجب الحذر [S1].", "used_sources": ["S1"]})
    engine = PharmaLensEngine(index=index, llm=llm, memory=ConversationMemory(5),
                              query_translator=QueryTranslator([FakeBackend(None)]))
    engine.ask("زيرتك", session_id="off")
    r = engine.ask("ينفع أسوق عربية بعده؟", session_id="off")
    assert r.found and "USER QUESTION IN ENGLISH" not in llm.last_prompt


def test_bare_drug_names_are_not_translated(index) -> None:
    backend = FakeBackend("Zyrtec")
    llm = FakeLLM({"found": True, "answer": "يستخدم للحساسية [S1].", "used_sources": ["S1"]})
    PharmaLensEngine(index=index, llm=llm, query_translator=QueryTranslator([backend])).ask("زيرتك")
    assert backend.calls == []


# ----------------------------------------------------------------------------- short, grounded context

def test_trim_keeps_the_sentences_that_answer_the_question() -> None:
    text = ("Do not use if you have ever had an allergic reaction to this product. Ask a doctor before use if you "
            "have liver or kidney disease. When using this product drowsiness may occur; be careful when driving a "
            "motor vehicle or operating machinery. Keep out of reach of children. In case of overdose, get medical "
            "help or contact a Poison Control Center right away. Store between 20 and 25 C.")
    out = trim_source(text, focus_terms("Can I drive a car after it?"), 200)
    assert "driving a motor vehicle" in out and len(out) <= 205 and out.endswith("…")
    assert trim_source(text, [], 10_000) == text


def test_trim_handles_chunks_without_punctuation() -> None:
    text = " ".join(["filler"] * 120) + " take with food or milk if stomach upset occurs " + " ".join(["more"] * 80)
    out = trim_source(text, focus_terms("Can I take it on an empty stomach?"), 160)
    assert "with food or milk" in out and len(out) <= 170


def test_doses_the_sources_do_not_state_are_removed() -> None:
    sources = ["Adults and children 12 years and over: take 1 tablet daily; do not take more than 10 mg in 24 hours."]
    answer = "Yes, with caution [S1]. Take 1 tablet daily [S1]. The usual adult dose is 500 mg [S2]. Max 10 mg [S1]."
    assert remove_unsupported_doses(answer, sources) == "Yes, with caution [S1]. Take 1 tablet daily [S1]. Max 10 mg [S1]."
    assert remove_unsupported_doses("الجرعة 500 ملغ [S1]. يستخدم للحمى [S1].", ["fever"]) == "يستخدم للحمى [S1]."


def test_diverse_selection_spreads_sections(retriever, analyzer) -> None:
    class R:
        def __init__(self, section: str) -> None:
            self.chunk = type("C", (), {"section": section})()

    ranked = [R("warnings"), R("warnings"), R("warnings"), R("dosage"), R("storage")]
    assert [r.chunk.section for r in diverse(ranked, 4)] == ["warnings", "warnings", "dosage", "storage"]
    assert len(diverse(ranked[:3], 3)) == 3   # only one section available: still fills k


def test_engine_prompt_uses_trimmed_sources(index) -> None:
    llm = FakeLLM({"found": True, "answer": "Use caution [S1].", "used_sources": ["S1"]})
    PharmaLensEngine(index=index, llm=llm, source_chars=200).ask("Can I drive after taking Zyrtec?")
    blocks = llm.last_prompt.split("SOURCES:")[1].split("INSTRUCTIONS:")[0].split("\n[S")
    assert all(len(b.split("\n", 1)[1]) <= 260 for b in blocks if "\n" in b)  # each excerpt is capped


# ----------------------------------------------------------------------------- verdict + explanation

def test_verdict_is_put_in_front_of_the_explanation() -> None:
    from src.rag.engine import compose_answer

    assert compose_answer("Use caution", "It may cause drowsiness [S1].") == "Use caution. It may cause drowsiness [S1]."
    assert compose_answer("Yes", "Yes, with food [S1].") == "Yes, with food [S1]."            # no duplicate
    assert compose_answer("Overview", "Used for allergies [S1].") == "Used for allergies [S1]."
    assert compose_answer("Use caution", "قد يسبب النعاس [S1].") == "يُستخدم بحذر. قد يسبب النعاس [S1]."  # Arabic body
    assert compose_answer("No", "") == "No"


def test_overview_ignores_the_verdict(index) -> None:
    llm = FakeLLM({"found": True, "verdict": "Use caution", "answer": "Used to relieve allergy symptoms [S1].",
                   "used_sources": ["S1"]})
    r = PharmaLensEngine(index=index, llm=llm).ask("Zyrtec")
    assert r.answer == "Used to relieve allergy symptoms [S1]."


def test_situation_words_are_added_to_the_search(analyzer) -> None:
    a = analyzer.analyze("ينفع آخده على معدة فاضية؟", context_drugs=["ibuprofen"])
    a.query_en = "Is it okay to take it on an empty stomach?"
    dense, sparse = search_queries(a)
    assert "food" in sparse and "milk" in sparse and "food" in dense[0]


def test_empty_stomach_question_reaches_the_food_rule(analyzer, retriever) -> None:
    a = analyzer.analyze("ينفع آخده على معدة فاضية؟", context_drugs=["ibuprofen"])
    a.query_en = "Is it okay to take it on an empty stomach?"
    texts = " ".join(r.chunk.text.lower() for r in retriever.retrieve(a))
    assert "food" in texts or "milk" in texts


def test_brackets_that_are_not_citations_are_removed(index) -> None:
    llm = FakeLLM({"found": True, "verdict": "Consult a doctor",
                   "answer": "يجب استشارة الطبيب قبل استخدام الدواء [acetaminophen] أثناء الحمل [S1].", "used_sources": ["S1"]})
    r = PharmaLensEngine(index=index, llm=llm).ask("هل البنادول مناسب للحوامل؟")
    assert "[acetaminophen]" not in r.answer and "الدواء acetaminophen أثناء الحمل [S1]" in r.answer
