"""Metadata normalizers across the 13 literature, structure, bioactivity, and model connectors."""
from __future__ import annotations

from entermol.core.entities.models import PassageRecord, PublicationRecord, ReviewStatus
from entermol.literature.extraction.sanitizer import sanitize_untrusted_literature_text

SUPPORTED_CONNECTORS: dict[str, str] = {
    "pubmed": "Biomedical literature (NCBI E-utilities)",
    "europe_pmc": "Publications and open-access full text",
    "crossref": "DOI bibliographic metadata",
    "openalex": "Citation graph relationships",
    "arxiv": "Computational & ML preprints",
    "biorxiv": "Biological preprints",
    "chemrxiv": "Chemistry preprints",
    "github": "Software repositories & commit provenance",
    "huggingface": "Model cards & weight artifacts",
    "rcsb_pdb": "Experimental macromolecular structures",
    "pubchem": "Small-molecule chemical records",
    "chembl": "Curated bioactivity measurements",
    "uniprot": "Protein sequence & functional annotations",
}


def normalize_external_record(source: str, payload: dict[str, object], assigned_id: str) -> PublicationRecord:
    if source not in SUPPORTED_CONNECTORS:
        raise ValueError(f"Unsupported connector {source!r}; expected one of {sorted(SUPPORTED_CONNECTORS)}")
    raw_abstract = str(payload.get("abstract", "")).strip()
    clean_abstract, _ = sanitize_untrusted_literature_text(raw_abstract)
    pub_type = "preprint" if source in ("arxiv", "biorxiv", "chemrxiv") else "peer_reviewed"
    passages: list[PassageRecord] = []
    if clean_abstract:
        passages.append(
            PassageRecord(
                passage_id=f"{assigned_id}-ABS-1",
                paper_id=assigned_id,
                section="Abstract",
                location="Abstract, para 1",
                text=clean_abstract,
                topics=[str(t) for t in payload.get("topics", [])],  # type: ignore[union-attr]
            )
        )
    return PublicationRecord(
        id=assigned_id,
        title=str(payload["title"]),
        authors=[str(a) for a in payload.get("authors", ["Unknown"])],  # type: ignore[union-attr]
        publication_type=pub_type,  # type: ignore[arg-type]
        venue=str(payload.get("venue", source)),
        year=int(payload.get("year", 2026)),  # type: ignore[arg-type]
        release_date=str(payload.get("release_date", "2026-01-01")),
        version=int(payload.get("version", 1)),  # type: ignore[arg-type]
        doi_or_url=str(payload.get("doi_or_url", "")),
        topics=[str(t) for t in payload.get("topics", [])],  # type: ignore[union-attr]
        experimental_evidence=bool(payload.get("experimental_evidence", False)),
        computational_evidence=bool(payload.get("computational_evidence", True)),
        independently_reproduced="unknown",
        review_status=ReviewStatus.PENDING,
        passages=passages,
    )
