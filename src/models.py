"""Core data models shared across ingestion and indexing."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SECTION_NAMES: tuple[str, ...] = (
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "warnings_and_precautions",
    "drug_interactions",
    "adverse_reactions",
    "pregnancy_and_lactation",
    "storage_and_handling",
)

SourceType = Literal["openFDA", "user_upload"]


class Leaflet(BaseModel):
    """A structured drug leaflet, one per generic active ingredient."""

    drug_generic: str = Field(description="Canonical snake_case generic key, e.g. 'acetaminophen'.")
    display_name: str
    category: str
    source_type: SourceType = "openFDA"
    source_url: str | None = None
    set_id: str | None = None
    label_id: str | None = None
    effective_time: str | None = None
    product_type: str | None = None
    route: list[str] = Field(default_factory=list)
    fda_generic_name: str | None = None
    us_brand_names: list[str] = Field(default_factory=list)
    product_note: str | None = Field(default=None, description="Caveat about the specific label/strength indexed.")
    sections: dict[str, str] = Field(default_factory=dict)

    def non_empty_sections(self) -> list[str]:
        return [s for s in SECTION_NAMES if self.sections.get(s, "").strip()]


class Chunk(BaseModel):
    """A retrievable unit of text. Never spans more than one leaflet section."""

    chunk_id: str
    text: str
    drug_generic: str
    display_name: str
    brand_names: list[str] = Field(default_factory=list)
    section: str
    source_file: str
    source_type: SourceType = "openFDA"
    chunk_index: int = 0

    def metadata(self) -> dict[str, str | int]:
        """Flat metadata (vector stores accept only scalar values)."""
        return {
            "drug_generic": self.drug_generic,
            "display_name": self.display_name,
            "brand_names": "|".join(self.brand_names),
            "section": self.section,
            "source_file": self.source_file,
            "source_type": self.source_type,
            "chunk_index": self.chunk_index,
        }
