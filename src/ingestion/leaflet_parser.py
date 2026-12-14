"""Turn raw openFDA label records into clean, section-structured Leaflets."""
from __future__ import annotations

import re
from typing import Any

from src.ingestion.drug_catalog import DrugTarget
from src.ingestion.openfda_client import OTC, RX
from src.models import SECTION_NAMES, Leaflet
from src.text_utils import clean_leaflet_text, strip_leading_header, truncate_at_sentence

MAX_SECTION_CHARS = 20_000

# openFDA field(s) -> target section, in priority order. Optional prefix labels the sub-part.
SECTION_FIELD_MAP: dict[str, list[tuple[str, str]]] = {
    "indications_and_usage": [("indications_and_usage", ""), ("purpose", "Purpose: ")],
    "dosage_and_administration": [
        ("dosage_and_administration", ""),
        ("dosage_forms_and_strengths", "Dosage forms and strengths: "),
    ],
    "contraindications": [("contraindications", ""), ("do_not_use", "")],
    "warnings_and_precautions": [
        ("boxed_warning", "BOXED WARNING: "),
        ("warnings_and_cautions", ""),
        ("warnings", ""),
        ("precautions", ""),
        ("general_precautions", ""),
        ("ask_doctor", ""),
        ("when_using", ""),
        ("stop_use", ""),
        ("keep_out_of_reach_of_children", ""),
    ],
    "drug_interactions": [("drug_interactions", ""), ("ask_doctor_or_pharmacist", "")],
    "adverse_reactions": [("adverse_reactions", "")],
    "pregnancy_and_lactation": [
        ("pregnancy", ""),
        ("pregnancy_or_breast_feeding", ""),
        ("nursing_mothers", "Nursing mothers: "),
        ("lactation", "Lactation: "),
    ],
    "storage_and_handling": [("storage_and_handling", ""), ("other_information", "")],
}

_LACTATION_RE = re.compile(r"8\.2\s+Lactation.*?(?=\s8\.[3-9]\s|\Z)", re.S | re.I)
_PREGNANCY_RE = re.compile(r"8\.1\s+Pregnancy.*?(?=\s8\.[2-9]\s|\Z)", re.S | re.I)
_STORAGE_RE = re.compile(r"([^.]*\b(?:store|storage|stored)\b[^.]*\.)", re.I)


def _field_text(record: dict[str, Any], field: str) -> str:
    value = record.get(field)
    if not value:
        return ""
    parts = value if isinstance(value, list) else [value]
    return clean_leaflet_text("\n".join(str(p) for p in parts))


def _build_section(record: dict[str, Any], section: str) -> str:
    blocks: list[str] = []
    for field, prefix in SECTION_FIELD_MAP[section]:
        text = strip_leading_header(_field_text(record, field))
        if text and text not in blocks:
            blocks.append(prefix + text)
    return "\n\n".join(blocks)


def _fallbacks(record: dict[str, Any], sections: dict[str, str]) -> None:
    """Fill gaps from broader fields (PLLR 'use in specific populations', 'how supplied')."""
    populations = _field_text(record, "use_in_specific_populations")
    if populations:
        found = [m.group(0).strip() for rx in (_PREGNANCY_RE, _LACTATION_RE) if (m := rx.search(populations))]
        if not sections["pregnancy_and_lactation"]:
            sections["pregnancy_and_lactation"] = "\n\n".join(found) if found else populations
        elif "lactation" not in sections["pregnancy_and_lactation"].lower():
            lact = _LACTATION_RE.search(populations)
            if lact:
                sections["pregnancy_and_lactation"] += "\n\n" + lact.group(0).strip()
    if not sections["storage_and_handling"]:
        how_supplied = _field_text(record, "how_supplied")
        storage_sentences = _STORAGE_RE.findall(how_supplied)
        if storage_sentences:
            sections["storage_and_handling"] = " ".join(s.strip() for s in storage_sentences)
        elif how_supplied:
            sections["storage_and_handling"] = strip_leading_header(how_supplied)


def parse_label(record: dict[str, Any], target: DrugTarget) -> Leaflet:
    sections: dict[str, str] = {name: _build_section(record, name) for name in SECTION_NAMES}
    _fallbacks(record, sections)
    for name, text in sections.items():
        sections[name], _ = truncate_at_sentence(text, MAX_SECTION_CHARS)

    openfda = record.get("openfda", {}) or {}
    set_id = record.get("set_id")
    brands = sorted({b.strip().title() for b in openfda.get("brand_name", []) if b.strip()})
    return Leaflet(
        drug_generic=target.key,
        display_name=target.display_name,
        category=target.category,
        source_type="openFDA",
        source_url=f"https://api.fda.gov/drug/label.json?search=set_id:{set_id}" if set_id else None,
        set_id=set_id,
        label_id=record.get("id"),
        effective_time=record.get("effective_time"),
        product_type=(openfda.get("product_type") or [None])[0],
        route=list(openfda.get("route", [])),
        fda_generic_name=(openfda.get("generic_name") or [None])[0],
        us_brand_names=brands[:15],
        sections=sections,
    )


# ---------------------------------------------------------------- candidate selection

def _is_matching_ingredient(record: dict[str, Any], target: DrugTarget) -> bool:
    generics = [g.upper() for g in (record.get("openfda", {}) or {}).get("generic_name", [])]
    if not generics:
        return False
    head = target.query.upper().split()[0]
    for g in generics:
        if head not in g:
            continue
        if target.combo:
            return all(word.upper() in g for word in target.query.split() if word.lower() != "and")
        if " AND " not in g and "," not in g and "/" not in g:
            return True
    return False


def score_record(record: dict[str, Any], target: DrugTarget) -> float:
    """Higher is better: section coverage dominates, then route/product preference, then richness."""
    leaflet = parse_label(record, target)
    coverage = len(leaflet.non_empty_sections())
    openfda = record.get("openfda", {}) or {}
    routes = [r.upper() for r in openfda.get("route", [])]
    product = (openfda.get("product_type") or [""])[0]
    preferred_product = RX if target.prefer == "rx" else OTC
    total_len = sum(len(t) for t in leaflet.sections.values())
    return (
        10.0 * coverage
        + (6.0 if target.route in routes else 0.0)
        + ((25.0 if target.prefer == "otc" else 4.0) if product == preferred_product else 0.0)
        + min(total_len, 60_000) / 20_000
        + _recency(record)
    )


def _recency(record: dict[str, Any]) -> float:
    """Mild tiebreak in [0, 0.5] favouring recently revised labels."""
    year = str(record.get("effective_time", ""))[:4]
    return max(0.0, min(0.5, (int(year) - 2000) / 60)) if year.isdigit() else 0.0


def select_best_record(records: list[dict[str, Any]], target: DrugTarget) -> dict[str, Any] | None:
    candidates = [r for r in records if _is_matching_ingredient(r, target)]
    if not candidates:
        return None
    return max(candidates, key=lambda r: score_record(r, target))
