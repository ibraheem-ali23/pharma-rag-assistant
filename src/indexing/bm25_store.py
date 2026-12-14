"""Persistent sparse BM25 index with bilingual (English/Arabic) stemming tokenizer."""
from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from py_rust_stemmers import SnowballStemmer
from rank_bm25 import BM25Okapi

from src.text_utils import contains_arabic, normalize_arabic

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_DIACRITICS_RE = re.compile(r"[ؗ-ًؚ-ْٰـ]")

_STOP_EN = frozenset(
    "a an and are as at be by can could do does for from has have how i if in is it its may me my of on or "
    "should that the their them then there these this to was what when which who will with you your".split()
)
_STOP_AR = frozenset(normalize_arabic(w) for w in (
    "في من على الى إلى عن ما ماذا هل هو هي هذا هذه ذلك التي الذي مع او أو و ثم كم كيف لماذا انا أنا "
    "اريد أريد عايز ممكن يمكن لو اذا إذا كان كانت عند بعد قبل دواء الدواء".split()
))


@lru_cache(maxsize=1)
def _stemmers() -> tuple[SnowballStemmer, SnowballStemmer]:
    return SnowballStemmer("english"), SnowballStemmer("arabic")


def bm25_tokenize(text: str) -> list[str]:
    """Lower-case, strip diacritics, drop stop words, stem (Snowball EN / AR), normalize Arabic letters."""
    en, ar = _stemmers()
    tokens: list[str] = []
    for raw in _WORD_RE.findall(_DIACRITICS_RE.sub("", text.casefold())):
        if raw == "_" or (len(raw) < 2 and not raw.isdigit()):
            continue
        if contains_arabic(raw):
            if normalize_arabic(raw) in _STOP_AR:
                continue
            tokens.append(normalize_arabic(ar.stem_word(raw)))
        else:
            if raw in _STOP_EN:
                continue
            tokens.append(en.stem_word(raw))
    return tokens


class BM25Store:
    """BM25 over chunk 'sparse texts'. Persisted as gzipped token lists; rebuilt in-memory on load."""

    FILENAME = "bm25_corpus.json.gz"

    def __init__(self, ids: list[str], tokenized: list[list[str]]) -> None:
        self.ids = ids
        self.tokenized = tokenized
        self._pos = {cid: i for i, cid in enumerate(ids)}
        self._bm25 = BM25Okapi(tokenized, k1=1.4, b=0.6)

    @classmethod
    def build(cls, ids: list[str], texts: list[str]) -> "BM25Store":
        return cls(ids, [bm25_tokenize(t) for t in texts])

    def add(self, ids: list[str], texts: list[str]) -> None:
        """Append new documents: only the new texts are tokenized; corpus statistics are refit."""
        for cid, text in zip(ids, texts):
            if cid in self._pos:
                self.tokenized[self._pos[cid]] = bm25_tokenize(text)
            else:
                self._pos[cid] = len(self.ids)
                self.ids.append(cid)
                self.tokenized.append(bm25_tokenize(text))
        self._bm25 = BM25Okapi(self.tokenized, k1=1.4, b=0.6)

    def save(self, index_dir: Path) -> Path:
        index_dir.mkdir(parents=True, exist_ok=True)
        path = index_dir / self.FILENAME
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump({"ids": self.ids, "tokens": self.tokenized}, fh, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, index_dir: Path) -> "BM25Store":
        with gzip.open(index_dir / cls.FILENAME, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(data["ids"], data["tokens"])

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: str, top_k: int = 50, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        q = bm25_tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        if allowed_ids is not None:
            mask = np.zeros(len(self.ids), dtype=bool)
            for cid in allowed_ids:
                if (i := self._pos.get(cid)) is not None:
                    mask[i] = True
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:top_k]
        return [(self.ids[i], float(scores[i])) for i in order if np.isfinite(scores[i]) and scores[i] > 0]
