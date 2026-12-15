from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.brands import BrandResolver  # noqa: E402
from src.config import BRAND_MAPPING_PATH, INDEX_DIR, LEAFLETS_DIR, get_settings  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live: needs real services (the local model server, faster-whisper model files, edge-tts / gTTS network); deselect with -m \"not live\"")


@pytest.fixture(scope="session")
def resolver() -> BrandResolver:
    if not BRAND_MAPPING_PATH.exists() or not any(LEAFLETS_DIR.glob("*.json")):
        pytest.fail("Data missing: run scripts/fetch_data.py and scripts/build_brand_mapping.py first.")
    return BrandResolver(registry_path=None)


@pytest.fixture(scope="session")
def index(resolver: BrandResolver):
    from src.indexing.hybrid_index import HybridIndex

    if not HybridIndex.exists(INDEX_DIR):
        idx = HybridIndex(INDEX_DIR, resolver=resolver)
        idx.build(LEAFLETS_DIR)
        return idx
    return HybridIndex.load(INDEX_DIR, resolver=resolver)


@pytest.fixture(scope="module")
def isolated_index(tmp_path_factory: pytest.TempPathFactory, index):
    """A private copy of the full persisted index, so upload tests never modify data/index."""
    from src.indexing.hybrid_index import HybridIndex

    root = tmp_path_factory.mktemp("pharmalens")
    shutil.copytree(INDEX_DIR, root / "index")
    uploads = root / "uploads"
    resolver = BrandResolver(registry_path=uploads / "registry.json")
    idx = HybridIndex.load(root / "index", embedder=index.embedder, resolver=resolver)
    idx.uploads_dir = uploads  # type: ignore[attr-defined]
    return idx


class FakeLLM:
    """Deterministic stand-in for the LLM: records every call and returns a canned or computed JSON object."""

    model = "fake-llm"
    accepts_images = True  # behaves like the cloud provider: reads leaflet images in one structured call

    def __init__(self, reply: dict[str, Any] | Callable[[str, list, dict], dict[str, Any]] | None = None) -> None:
        self.reply = reply or {"found": True, "answer": "Stub answer [S1].", "used_sources": ["S1"]}
        self.calls: list[dict[str, Any]] = []

    def generate_json(self, system: str, parts: list, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"system": system, "parts": parts, "schema": schema})
        return self.reply(system, parts, schema) if callable(self.reply) else dict(self.reply)

    @property
    def last_prompt(self) -> str:
        return "\n".join(p for p in self.calls[-1]["parts"] if isinstance(p, str))


@pytest.fixture()
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture(scope="session")
def live_llm():
    """The configured answer model (local llama-server by default); skipped when it is not available."""
    from src.rag.llm import create_llm

    settings = get_settings()
    llm = create_llm(settings)
    if llm is None:
        pytest.skip("no answer model configured")
    if settings.is_local and not llm.is_running():  # type: ignore[attr-defined]
        pytest.skip(f"local model server ({settings.llm_provider}) is not running - start it with run.bat")
    return llm
