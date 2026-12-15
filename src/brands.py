"""Bilingual brand/generic name resolution and drug-mention detection in free text."""
from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.config import BRAND_MAPPING_PATH, LEAFLETS_DIR, UPLOAD_REGISTRY_PATH
from src.text_utils import contains_arabic, normalize_for_match

_AR_PREFIXES: tuple[str, ...] = ("وبال", "وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ف", "ك")
_AR_WEAK_LETTERS = set("اوي")
_FUZZY_RATIO = 0.86
_MIN_FUZZY_LEN = 5
_MAX_SPLIT_TOKENS = 3   # speech-to-text often splits one brand into words: "كون كور", "الجلوك فاجي"
_MIN_SPLIT_LEN = 6


@dataclass(frozen=True)
class DrugMention:
    generic: str
    matched_text: str
    alias: str
    exact: bool


@dataclass(frozen=True)
class BrandNote:
    brand: str
    note_en: str
    note_ar: str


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
    """Maps brand names, generic names and Arabic synonyms to generic leaflet keys.

    Sources: openFDA leaflets, data/brand_mapping.json, and the user-upload registry
    (drugs registered at runtime via `register`).
    """

    def __init__(
        self,
        mapping_path: Path = BRAND_MAPPING_PATH,
        leaflets_dir: Path = LEAFLETS_DIR,
        registry_path: Path | None = UPLOAD_REGISTRY_PATH,
    ) -> None:
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        self.alias_to_generic: dict[str, str] = {}
        self.generic_to_brands: dict[str, list[str]] = {}
        self.product_notes: dict[str, str] = {}
        self._brand_notes: dict[str, BrandNote] = {}  # normalized alias -> note
        self._ar_skeletons: dict[str, str] = {}
        self._max_ngram = 1

        for p in sorted(leaflets_dir.glob("*.json")):
            leaflet = json.loads(p.read_text(encoding="utf-8"))
            key = leaflet["drug_generic"]
            for name in (key, key.replace("_", " "), leaflet.get("display_name", "")):
                self._add(name, key)
            if leaflet.get("product_note"):
                self.product_notes[key] = leaflet["product_note"]
        for brand in data["brands"]:
            g = brand["generic"]
            names = (brand["brand_en"], brand["brand_ar"], *brand.get("aliases", []))
            for name in names:
                self._add(name, g)
            self.generic_to_brands.setdefault(g, []).extend([brand["brand_en"], brand["brand_ar"]])
            if brand.get("note_en"):
                note = BrandNote(brand["brand_en"], brand["note_en"], brand.get("note_ar", brand["note_en"]))
                for name in names:
                    self._brand_notes[normalize_for_match(name)] = note
        for g, names in data.get("generic_synonyms", {}).items():
            for name in names:
                self._add(name, g)

        if registry_path is not None and registry_path.exists():
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            for entry in registry.get("uploads", []):
                self.register(entry["drug_generic"], entry.get("names", []))

    def _add(self, name: str, generic: str) -> None:
        norm = normalize_for_match(name)
        if not norm:
            return
        self.alias_to_generic.setdefault(norm, generic)
        if contains_arabic(norm) and len(skel := _skeleton(norm)) >= 4:
            self._ar_skeletons.setdefault(skel, generic)
        self._max_ngram = max(self._max_ngram, len(norm.split()))

    # ------------------------------------------------------------------ public API
    @property
    def generics(self) -> set[str]:
        return set(self.alias_to_generic.values())

    def register(self, generic: str, names: list[str]) -> None:
        """Register a (possibly new) drug and its names so it is immediately resolvable."""
        for name in (generic, generic.replace("_", " "), *names):
            self._add(name, generic)
        brands = [n for n in names if normalize_for_match(n) != normalize_for_match(generic)]
        if brands:
            existing = self.generic_to_brands.setdefault(generic, [])
            existing.extend(b for b in brands if b not in existing)

    def brands_for(self, generic: str) -> list[str]:
        return list(dict.fromkeys(self.generic_to_brands.get(generic, [])))

    def brand_note(self, mention: DrugMention) -> BrandNote | None:
        return self._brand_notes.get(mention.alias) or self._brand_notes.get(normalize_for_match(mention.matched_text))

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
                if mention is None and 1 < n <= _MAX_SPLIT_TOKENS:
                    mention = self._match_split(tokens[i:i + n])
                if mention:
                    found.append(mention)
                    for j in range(i, i + n):
                        used[j] = True
        # keep order of appearance in the text
        found.sort(key=lambda m: tokens.index(m.matched_text.split()[0]) if m.matched_text.split()[0] in tokens else 0)
        unique: dict[str, DrugMention] = {}
        for m in found:
            unique.setdefault(m.generic, m)
        return list(unique.values())

    # ------------------------------------------------------------------ matching
    def _match_split(self, words: list[str]) -> DrugMention | None:
        """A brand name broken into several words by speech recognition, matched with the spaces removed."""
        if len({contains_arabic(w) for w in words}) > 1:
            return None
        joined = "".join(words)
        if len(joined) < _MIN_SPLIT_LEN:
            return None
        mention = self._match_span(joined)
        if mention is None:
            return None
        return DrugMention(mention.generic, " ".join(words), mention.alias, exact=False)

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
