"""Passage-level citation binding with SHA-256 content witnesses."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.entities.models import PassageRecord, PublicationRecord
from entermol.core.provenance.envelope import compute_sha256


@dataclass(frozen=True)
class CitationWitness:
    paper_id: str
    paper_version: int
    publication_type: str
    passage_id: str
    location: str
    verbatim_quote: str
    passage_sha256: str


def bind_passage_citation(paper: PublicationRecord, passage: PassageRecord) -> CitationWitness:
    return CitationWitness(
        paper_id=paper.id,
        paper_version=paper.version,
        publication_type=paper.publication_type,
        passage_id=passage.passage_id,
        location=passage.location,
        verbatim_quote=passage.text.strip(),
        passage_sha256=compute_sha256(passage.text.strip()),
    )
