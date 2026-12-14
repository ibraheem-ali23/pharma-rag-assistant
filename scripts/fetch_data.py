"""Fetch drug leaflets from the openFDA Drug Labeling API and save them as structured JSON.

Usage:  .venv\\Scripts\\python scripts\\fetch_data.py [--max-drugs 80] [--refresh]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import LEAFLETS_DIR, RAW_CACHE_DIR, get_settings  # noqa: E402
from src.ingestion.drug_catalog import DRUG_CATALOG, DrugTarget  # noqa: E402
from src.ingestion.leaflet_parser import parse_label, select_best_record  # noqa: E402
from src.ingestion.openfda_client import OTC, RX, OpenFDAClient  # noqa: E402
from src.models import Leaflet  # noqa: E402

log = logging.getLogger("fetch_data")
MIN_SECTIONS_FOR_COMPLETE = 5
REQUIRED_SECTIONS = ("indications_and_usage", "dosage_and_administration", "warnings_and_precautions")


def is_complete(leaflet: Leaflet) -> bool:
    present = set(leaflet.non_empty_sections())
    return len(present) >= MIN_SECTIONS_FOR_COMPLETE and all(s in present for s in REQUIRED_SECTIONS)


def fetch_one(client: OpenFDAClient, target: DrugTarget) -> Leaflet | None:
    order = (RX, OTC) if target.prefer == "rx" else (OTC, RX)
    records = []
    for product_type in order:
        records += client.search_labels(target.query, product_type=product_type, limit=15)
    best = select_best_record(records, target)
    return parse_label(best, target) if best else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-drugs", type=int, default=80)
    parser.add_argument("--refresh", action="store_true", help="ignore the raw HTTP cache")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.refresh and RAW_CACHE_DIR.exists():
        shutil.rmtree(RAW_CACHE_DIR)
    LEAFLETS_DIR.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    skipped: list[str] = []
    with OpenFDAClient(RAW_CACHE_DIR, api_key=get_settings().openfda_api_key) as client:
        for target in DRUG_CATALOG:
            if len(saved) >= args.max_drugs:
                break
            try:
                leaflet = fetch_one(client, target)
            except Exception as exc:  # keep going; one bad drug must not kill the run
                log.error("%-28s FAILED: %s", target.key, exc)
                skipped.append(target.key)
                continue
            if leaflet is None or not is_complete(leaflet):
                n = len(leaflet.non_empty_sections()) if leaflet else 0
                log.warning("%-28s skipped (sections=%d)", target.key, n)
                skipped.append(target.key)
                continue
            out = LEAFLETS_DIR / f"{target.key}.json"
            out.write_text(json.dumps(leaflet.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
            saved.append(target.key)
            log.info(
                "%-28s ok  sections=%d  %s  %s",
                target.key, len(leaflet.non_empty_sections()), leaflet.product_type, ",".join(leaflet.route),
            )

    print(f"\nSaved {len(saved)} leaflets to {LEAFLETS_DIR}")
    if skipped:
        print(f"Skipped {len(skipped)}: {', '.join(skipped)}")
    return 0 if len(saved) >= 50 else 1


if __name__ == "__main__":
    raise SystemExit(main())
