from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.brands import BrandResolver  # noqa: E402
from src.config import BRAND_MAPPING_PATH, INDEX_DIR, LEAFLETS_DIR  # noqa: E402


@pytest.fixture(scope="session")
def resolver() -> BrandResolver:
    if not BRAND_MAPPING_PATH.exists() or not any(LEAFLETS_DIR.glob("*.json")):
        pytest.fail("Data missing: run scripts/fetch_data.py and scripts/build_brand_mapping.py first.")
    return BrandResolver()


@pytest.fixture(scope="session")
def index(resolver: BrandResolver):
    from src.indexing.hybrid_index import HybridIndex

    if not HybridIndex.exists(INDEX_DIR):
        idx = HybridIndex(INDEX_DIR, resolver=resolver)
        idx.build(LEAFLETS_DIR)
        return idx
    return HybridIndex.load(INDEX_DIR, resolver=resolver)
