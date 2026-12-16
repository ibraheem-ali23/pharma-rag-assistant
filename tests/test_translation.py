"""Arabic rendering of English answers: citation-safe splitting, online translator with timeout / pause,
offline local-model fallback with a medical glossary, and the medical sanitizer."""
from __future__ import annotations

import time

import pytest

import src.rag.translation as translation
from src.rag.translation import (
    GoogleAnswerTranslator, LocalAnswerTranslator, MyMemoryAnswerTranslator, TranslationError, TranslatorChain, Unit,
    is_mostly_arabic, local_translation_prompt, sanitize_arabic_medical, split_cited, translate_units,
)

ANSWER = ("Adults and children 12 years and over: take 2 caplets every 6 hours [S1]. "
          "Do not take more than 6 caplets in 24 hours [S1][S2]. Store below 25 C.")
ARABIC_LINES = ("البالغون والأطفال من 12 سنة فأكثر: قرصان كل 6 ساعات\n"
                "لا تتناول أكثر من 6 أقراص خلال 24 ساعة\n"
                "يحفظ في درجة حرارة أقل من 25 درجة مئوية.")
EXPECTED = ("البالغون والأطفال من 12 سنة فأكثر: قرصان كل 6 ساعات [S1]. "
            "لا تتناول أكثر من 6 أقراص خلال 24 ساعة [S1][S2]. يحفظ في درجة حرارة أقل من 25 درجة مئوية.")


# ----------------------------------------------------------------------------- citation-safe splitting

def test_split_keeps_each_sentence_with_its_own_markers() -> None:
    assert split_cited(ANSWER) == [
        Unit("Adults and children 12 years and over: take 2 caplets every 6 hours", " [S1]."),
        Unit("Do not take more than 6 caplets in 24 hours", " [S1][S2]."),
        Unit("Store below 25 C.", ""),
    ]


def test_translate_units_sends_no_markers_and_puts_them_back() -> None:
    sent: list[str] = []

    def fake(text: str) -> str:
        sent.append(text)
        return ARABIC_LINES

    assert translate_units(ANSWER, fake) == EXPECTED
    assert "[S" not in sent[0] and sent[0].count("\n") == 2


def test_translate_units_falls_back_to_appending_markers_when_lines_merge() -> None:
    out = translate_units(ANSWER, lambda text: "نص مترجم في سطر واحد [S9]")
    assert out == "نص مترجم في سطر واحد [S1][S2]"  # invented markers dropped, the real ones kept


# ----------------------------------------------------------------------------- medical sanitizer

def test_sanitizer_repairs_food_words_used_for_tablets() -> None:
    arabic = "لا تتناول أكثر من 10 أطعمة خلال 24 ساعة، وخذ 1 طعم كل 6 ساعات [S1]."
    assert sanitize_arabic_medical(arabic, "Do not take more than 10 caplets [S1].") == \
        "لا تتناول أكثر من 10 أقراص خلال 24 ساعة، وخذ 1 قرص كل 6 ساعات [S1]."
    assert sanitize_arabic_medical("لا تتجاوز 4 أطعمة يوميًا", "Do not exceed 4 doses daily") == "لا تتجاوز 4 جرعات يوميًا"


def test_sanitizer_translates_glossary_terms_and_drops_english_boilerplate() -> None:
    arabic = "خذ قرصين مع Tylenol، unless directed by a doctor. Keep out of reach of children. استشر healthcare provider."
    out = sanitize_arabic_medical(arabic, "")
    assert "ما لم يوصِ الطبيب بغير ذلك" in out and "استشر الطبيب." in out
    assert "Tylenol" in out and "Keep out of reach" not in out  # drug name kept, untranslated sentence dropped


def test_mostly_arabic() -> None:
    assert is_mostly_arabic("يُستخدم Zyloric لعلاج النقرس [S1].")
    assert not is_mostly_arabic("Zyloric is used to treat gout [S1].")


# ----------------------------------------------------------------------------- online translator

def test_google_translator_translates_lines_and_keeps_markers() -> None:
    calls: list[str] = []
    g = GoogleAnswerTranslator(translate_fn=lambda text, *_: calls.append(text) or ARABIC_LINES)
    assert g.to_arabic(ANSWER) == EXPECTED and len(calls) == 1


def test_google_translator_failure_pauses_it_so_offline_answers_stay_fast() -> None:
    calls: list[str] = []

    def blocked(text: str, *_: str) -> str:
        calls.append(text)
        raise RuntimeError("TooManyRequests: HTTP 429")

    g = GoogleAnswerTranslator(translate_fn=blocked, cooldown_s=300)
    with pytest.raises(TranslationError, match="429"):
        g.to_arabic(ANSWER)
    with pytest.raises(TranslationError, match="paused"):
        g.to_arabic(ANSWER)
    assert len(calls) == 1  # the second answer did not wait on the network again


def test_google_translator_has_a_hard_timeout() -> None:
    def hangs(text: str, *_: str) -> str:
        time.sleep(5)
        return ARABIC_LINES

    g = GoogleAnswerTranslator(translate_fn=hangs, timeout_s=0.2)
    t0 = time.perf_counter()
    with pytest.raises(TranslationError, match="timed out"):
        g.to_arabic(ANSWER)
    assert time.perf_counter() - t0 < 2


def test_google_translator_rejects_non_arabic_output() -> None:
    with pytest.raises(TranslationError):
        GoogleAnswerTranslator(translate_fn=lambda text, *_: text).to_arabic(ANSWER)


# ----------------------------------------------------------------------------- offline translator (local model)

class FakeTextLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate_text(self, system: str, text: str, max_tokens: int = 500) -> str:
        self.calls.append((system, text))
        return self.reply


def test_local_translator_uses_the_glossary_and_sanitizes() -> None:
    llm = FakeTextLLM("خذ 2 أطعمة كل 6 ساعات\nلا تتناول أكثر من 6 أطعمة خلال 24 ساعة\nيحفظ في مكان بارد.")
    out = LocalAnswerTranslator(llm).to_arabic(ANSWER)
    assert out == "خذ 2 أقراص كل 6 ساعات [S1]. لا تتناول أكثر من 6 أقراص خلال 24 ساعة [S1][S2]. يحفظ في مكان بارد."
    system, text = llm.calls[0]
    assert "caplets = أقراص" in system and "dose = جرعة" in system and "[S" not in text
    assert system == local_translation_prompt()


def test_local_translator_rejects_leaked_scripts_and_english() -> None:
    with pytest.raises(TranslationError, match="other scripts"):
        LocalAnswerTranslator(FakeTextLLM("剂量 قرصان كل 6 ساعات")).to_arabic("Take 2 caplets [S1].")
    with pytest.raises(TranslationError, match="did not return Arabic"):
        LocalAnswerTranslator(FakeTextLLM("Take two caplets")).to_arabic("Take 2 caplets [S1].")


# ----------------------------------------------------------------------------- chain

def test_chain_falls_back_to_the_local_model_when_offline() -> None:
    def offline(text: str, *_: str) -> str:
        raise ConnectionError("no internet")

    local = LocalAnswerTranslator(FakeTextLLM(ARABIC_LINES))
    chain = TranslatorChain([GoogleAnswerTranslator(translate_fn=offline), local])
    assert chain.to_arabic(ANSWER) == EXPECTED and chain.last_used == "local-llm"
    assert chain.name == "google -> local-llm"


def test_chain_prefers_the_online_translator() -> None:
    local = FakeTextLLM("unused")
    chain = TranslatorChain([GoogleAnswerTranslator(translate_fn=lambda t, *_: ARABIC_LINES), LocalAnswerTranslator(local)])
    assert chain.to_arabic(ANSWER) == EXPECTED and chain.last_used == "google" and local.calls == []


def test_chain_reports_every_failure() -> None:
    chain = TranslatorChain([LocalAnswerTranslator(FakeTextLLM("still English"))])
    with pytest.raises(TranslationError, match="local-llm"):
        chain.to_arabic(ANSWER)
    assert chain.last_used is None


def test_sanitizer_repairs_english_words_glued_to_arabic_prefixes() -> None:
    out = sanitize_arabic_medical("الdrug يستخدم لخفض الحرارة. الجرعة المعتادة للadults هي 500 mg [S2]. اسأل الdoctor.", "")
    assert out == "الدواء يستخدم لخفض الحرارة. الجرعة المعتادة للبالغين هي 500 mg [S2]. اسأل الطبيب."


# ----------------------------------------------------------------------------- MyMemory (second online backend)

def test_chain_uses_mymemory_when_google_is_blocked() -> None:
    def blocked(text: str, *_: str) -> str:
        raise RuntimeError("TooManyRequests: HTTP 429")

    chain = TranslatorChain([GoogleAnswerTranslator(translate_fn=blocked),
                             MyMemoryAnswerTranslator(translate_fn=lambda t, *_: ARABIC_LINES),
                             LocalAnswerTranslator(FakeTextLLM("unused"))])
    assert chain.to_arabic(ANSWER) == EXPECTED and chain.last_used == "mymemory"


def test_mymemory_sends_batches_under_its_500_character_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    class FakeMyMemory:
        def __init__(self, source: str, target: str) -> None:
            assert (source, target) == ("en-GB", "ar-SA")

        def translate(self, text: str) -> str:
            sent.append(text)
            return "\n".join("سطر" for _ in text.split("\n"))

    import deep_translator
    monkeypatch.setattr(deep_translator, "MyMemoryTranslator", FakeMyMemory)
    lines = "\n".join(f"Sentence number {i} about the usual adult dose of the medicine" for i in range(20))
    out = translation._mymemory_translate(lines)
    assert all(len(batch) <= 480 for batch in sent) and len(sent) > 1
    assert out.split("\n") == ["سطر"] * 20


def test_mymemory_quota_message_is_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class QuotaMyMemory:
        def __init__(self, source: str, target: str) -> None: ...

        def translate(self, text: str) -> str:
            return "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY"

    import deep_translator
    monkeypatch.setattr(deep_translator, "MyMemoryTranslator", QuotaMyMemory)
    with pytest.raises(TranslationError, match="quota"):
        MyMemoryAnswerTranslator().to_arabic(ANSWER)
