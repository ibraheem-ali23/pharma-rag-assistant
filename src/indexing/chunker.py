"""Section-aware chunker: splits each leaflet section independently (never mixes sections)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.models import SECTION_NAMES, Chunk, Leaflet, SourceType

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:؟؛])\s+(?=[A-Z0-9•(\[\"'؀-ۿ])|\n+")

DEFAULT_TARGET_CHARS = 650   # ~130-160 tokens: fits the multilingual MiniLM window
DEFAULT_OVERLAP_CHARS = 120
MIN_CHUNK_CHARS = 40


def _split_units(text: str, max_unit: int) -> list[str]:
    """Split into sentence-like units; hard-wrap any unit that is still too long."""
    units: list[str] = []
    for piece in _SENTENCE_SPLIT_RE.split(text):
        piece = piece.strip()
        if not piece:
            continue
        while len(piece) > max_unit:
            cut = piece.rfind(" ", 0, max_unit)
            cut = cut if cut > max_unit // 2 else max_unit
            units.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            units.append(piece)
    return units


def chunk_text(text: str, target_chars: int = DEFAULT_TARGET_CHARS, overlap_chars: int = DEFAULT_OVERLAP_CHARS) -> list[str]:
    """Greedy sentence packing with a sentence-level overlap between consecutive chunks."""
    units = _split_units(text, max_unit=target_chars)
    chunks: list[str] = []
    current: list[str] = []
    n_carried = 0  # leading units of `current` that are overlap copied from the previous chunk
    size = 0
    for unit in units:
        if current and size + len(unit) + 1 > target_chars:
            chunks.append(" ".join(current))
            # carry trailing sentences (up to overlap_chars) into the next chunk
            carry: list[str] = []
            carried = 0
            for prev in reversed(current):
                if carried + len(prev) > overlap_chars:
                    break
                carry.insert(0, prev)
                carried += len(prev) + 1
            current, size, n_carried = carry, carried, len(carry)
        current.append(unit)
        size += len(unit) + 1
    fresh = current[n_carried:] if chunks else current
    if fresh:
        tail = " ".join(fresh)
        if chunks and len(tail) < MIN_CHUNK_CHARS:
            chunks[-1] = chunks[-1] + " " + tail  # merge only new text, never the overlap
        else:
            chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


def chunk_leaflet(
    leaflet: Leaflet,
    source_file: str,
    brand_names: list[str] | None = None,
    source_type: SourceType | None = None,
    id_prefix: str = "",
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in SECTION_NAMES:
        text = leaflet.sections.get(section, "").strip()
        if not text:
            continue
        for i, piece in enumerate(chunk_text(text, target_chars, overlap_chars)):
            chunks.append(
                Chunk(
                    chunk_id=f"{id_prefix}{leaflet.drug_generic}::{section}::{i:03d}",
                    text=piece,
                    drug_generic=leaflet.drug_generic,
                    display_name=leaflet.display_name,
                    brand_names=brand_names or [],
                    section=section,
                    source_file=source_file,
                    source_type=source_type or leaflet.source_type,
                    chunk_index=i,
                )
            )
    return chunks


def load_leaflets(leaflets_dir: Path) -> list[tuple[Leaflet, Path]]:
    return [
        (Leaflet.model_validate(json.loads(p.read_text(encoding="utf-8"))), p)
        for p in sorted(leaflets_dir.glob("*.json"))
    ]
