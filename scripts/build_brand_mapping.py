"""Write data/brand_mapping.json from the curated catalog, validated against saved leaflets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BRAND_MAPPING_PATH, LEAFLETS_DIR  # noqa: E402
from src.ingestion.brand_catalog import BRAND_NOTES, BRANDS, GENERIC_SYNONYMS  # noqa: E402


def main() -> int:
    available = {p.stem for p in LEAFLETS_DIR.glob("*.json")}
    if not available:
        print("No leaflets found — run scripts/fetch_data.py first.")
        return 1

    brands, dropped = [], []
    for brand_en, brand_ar, generic, market, aliases in BRANDS:
        if generic not in available:
            dropped.append(f"{brand_en}->{generic}")
            continue
        entry = {"brand_en": brand_en, "brand_ar": brand_ar, "generic": generic, "market": market, "aliases": list(aliases)}
        if brand_en in BRAND_NOTES:
            entry["note_en"], entry["note_ar"] = BRAND_NOTES[brand_en]
        brands.append(entry)

    synonyms = {g: list(s) for g, s in GENERIC_SYNONYMS.items() if g in available}
    payload = {
        "version": 1,
        "description": "Brand (Arabic/English) -> generic leaflet key in data/leaflets/. "
        "generic_synonyms holds Arabic/INN names for generics.",
        "brands": brands,
        "generic_synonyms": synonyms,
    }
    BRAND_MAPPING_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"Wrote {len(brands)} brands covering {len({b['generic'] for b in brands})} generics -> {BRAND_MAPPING_PATH}")
    if dropped:
        print(f"Dropped (no leaflet): {', '.join(dropped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
