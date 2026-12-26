"""Scientific literature intelligence: hard-filter hybrid BM25+RRF retrieval, passage citations, and connectors."""

from entermol.literature.citations.witness import CitationWitness, bind_passage_citation
from entermol.literature.connectors.sources import SUPPORTED_CONNECTORS, normalize_external_record
from entermol.literature.extraction.sanitizer import sanitize_untrusted_literature_text
from entermol.literature.indexing.sqlite_index import SqlitePassageIndex
from entermol.literature.retrieval.hard_filter import EvidenceScopeFilter, HardFilterEvidenceRetriever, RetrievedPassage

__all__ = [
    "CitationWitness",
    "EvidenceScopeFilter",
    "HardFilterEvidenceRetriever",
    "RetrievedPassage",
    "SUPPORTED_CONNECTORS",
    "SqlitePassageIndex",
    "bind_passage_citation",
    "normalize_external_record",
    "sanitize_untrusted_literature_text",
]
