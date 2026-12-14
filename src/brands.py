"""Bilingual brand/generic name resolution and drug-mention detection in free text."""
from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.config import BRAND_MAPPING_PATH, LEAFLETS_DIR
from src.text_utils import contains_arabic, normalize_for_match

_AR_PREFIXES: tuple[str, ...] = ("وبال", "وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ف", "ك")
_AR_WEAK_LETTERS = set("اوي")
_FUZZY_RATIO = 0.86
_MIN_FUZZY_LEN = 5


@dataclass(frozen=True)
class DrugMention:
    generic: str
    matched_text: str
    alias: str
    exact: bool


def _skeleton(norm_ar: str) -> str:
    """Arabic consonant skeleton: drop long vowels after the first letter (بانادول ≈ بنادول)."""
    return norm_ar[:1] + "".join(c for c in norm_ar[1:] if c not in _AR_WEAK_LETTERS and c != " ")


def _prefix_variants(token: str) -> list[str]:
    variants = [token]
    for p in _AR_PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 3:
            variants.append(token[len(p):])
    return variants


class BrandResolver:
    """Maps brand names, generic names and Arabic synonyms to generic leaflet keys."""

    def __init__(self, mapping_path: Path = BRAND_MAPPING_PATH, leaflets_dir: Path = LEAFLETS_DIR) -> None:
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        self.alias_to_generic: dict[str, str] = {}
        self.generic_to_brands: dict[str, list[str]] = {}

        for p in sorted(leaflets_dir.glob("*.json")):
            leaflet = json.loads(p.read_text(encoding="utf-8"))
            key = leaflet["drug_generic"]
            for name in (key, key.replace("_", " "), leaflet.get("display_name", "")):
                self._add(name, key)
        for brand in data["brands"]:
            g = brand["generic"]
            for name in (brand["brand_en"], brand["brand_ar"], *brand.get("aliases", [])):
                self._add(name, g)
            self.generic_to_brands.setdefault(g, []).extend([brand["brand_en"], brand["brand_ar"]])
        for g, names in data.get("generic_synonyms", {}).items():
            for name in names:
                self._add(name, g)

        self._ar_skeletons: dict[str, str] = {
            _skeleton(a): g for a, g in self.alias_to_generic.items() if contains_arabic(a) and len(_skeleton(a)) >= 4
        }
        self._max_ngram = max(len(a.split()) for a in self.alias_to_generic)

    def _add(self, name: str, generic: str) -> None:
        norm = normalize_for_match(name)
        if norm:
            self.alias_to_generic.setdefault(norm, generic)

    # ------------------------------------------------------------------ public API
    @property
    def generics(self) -> set[str]:
        return set(self.alias_to_generic.values())

    def brands_for(self, generic: str) -> list[str]:
        return list(dict.fromkeys(self.generic_to_brands.get(generic, [])))

    def resolve(self, name: str) -> str | None:
        """Resolve a single brand/generic name (English or Arabic) to its generic key."""
        norm = normalize_for_match(name)
        if not norm:
            return None
        if norm in self.alias_to_generic:
            return self.alias_to_generic[norm]
        mention = self._match_span(norm)
        return mention.generic if mention else None

    def detect(self, text: str) -> list[DrugMention]:
        """Find every drug mentioned in free text (longest n-gram first, no overlaps)."""
        tokens = normalize_for_match(text).split()
        found: list[DrugMention] = []
        used = [False] * len(tokens)
        for n in range(min(self._max_ngram, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                if any(used[i:i + n]):
                    continue
                span = " ".join(tokens[i:i + n])
                mention = self._match_span(span, allow_fuzzy=(n == 1))
                if mention:
                    found.append(mention)
                    for j in range(i, i + n):
                        used[j] = True
        unique: dict[str, DrugMention] = {}
        for m in found:
            unique.setdefault(m.generic, m)
        return list(unique.values())

    # ------------------------------------------------------------------ matching
    def _match_span(self, span: str, allow_fuzzy: bool = True) -> DrugMention | None:
        candidates = _prefix_variants(span) if contains_arabic(span) else [span]
        for cand in candidates:
            if cand in self.alias_to_generic:
                return DrugMention(self.alias_to_generic[cand], span, cand, exact=True)
        if not allow_fuzzy:
            return None
        for cand in candidates:
            if contains_arabic(cand):
                skel = _skeleton(cand)
                if len(skel) >= 4 and skel in self._ar_skeletons:
                    return DrugMention(self._ar_skeletons[skel], span, cand, exact=False)
            if len(cand) >= _MIN_FUZZY_LEN:
                close = difflib.get_close_matches(cand, self.alias_to_generic.keys(), n=1, cutoff=_FUZZY_RATIO)
                if close:
                    return DrugMention(self.alias_to_generic[close[0]], span, close[0], exact=False)
        return None


@lru_cache(maxsize=1)
def get_resolver() -> BrandResolver:
    return BrandResolver()
