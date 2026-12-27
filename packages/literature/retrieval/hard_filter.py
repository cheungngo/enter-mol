r"""Hard-Filter Hybrid Scientific Evidence Retriever 2.0 (EQ-0005 / EQ-0117).

Design law from enter.grok.me:
  'All manuscripts searches the registry. A selection is a hard filter, not a ranking boost.
   Topics only narrow this list. A claim cites the passage it came from.
   No retrieved record may violate the declared scope, regardless of its semantic relevance.'

Stage 1 applies an exact Boolean set-restriction predicate D_allowed = { d in D : /\ P_i(d) }.
Stage 2 ranks ONLY admissible passages via multi-channel Reciprocal Rank Fusion:
  - BM25Okapi terminology
  - Character 4-gram cosine similarity
  - Scientific entity matching
  - Registered claim matching
  - Equation matching
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re

import numpy as np

from entermol.core.entities.models import EquationRecord, PassageRecord, PublicationRecord, ScientificClaim
from entermol.literature.citations.witness import CitationWitness, bind_passage_citation

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-_.]*", re.I)


def _tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def _char_ngrams(text: str, n: int = 4) -> Counter[str]:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    if len(norm) < n:
        return Counter([norm]) if norm else Counter()
    return Counter(norm[i : i + n] for i in range(len(norm) - n + 1))


@dataclass(frozen=True)
class EvidenceScopeFilter:
    """Hard Boolean filter controlling which registered manuscripts may supply evidence."""

    selected_paper_ids: frozenset[str] | None = None
    selected_topics: frozenset[str] | None = None
    publication_status: frozenset[str] | None = None  # e.g. {"peer_reviewed", "benchmark_audit"}
    allowed_claim_status: frozenset[str] | None = None  # e.g. {"AUTHOR_REPORTED", "REPRODUCED", "MEASURED"}
    include_preprints: bool = True
    exclude_preprints: bool = False
    require_experimental: bool = False
    require_independent_reproduction: bool = False
    require_registered_host: bool = False
    require_source_passage: bool = True
    require_versioned_dataset: bool = False
    exclude_superseded: bool = True
    verified_reviews_only: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_paper_ids": sorted(self.selected_paper_ids) if self.selected_paper_ids is not None else None,
            "selected_topics": sorted(self.selected_topics) if self.selected_topics is not None else None,
            "publication_status": sorted(self.publication_status) if self.publication_status is not None else None,
            "allowed_claim_status": sorted(self.allowed_claim_status) if self.allowed_claim_status is not None else None,
            "include_preprints": self.include_preprints and not self.exclude_preprints,
            "require_experimental": self.require_experimental,
            "require_independent_reproduction": self.require_independent_reproduction,
            "require_registered_host": self.require_registered_host,
            "require_source_passage": self.require_source_passage,
            "require_versioned_dataset": self.require_versioned_dataset,
            "exclude_superseded": self.exclude_superseded,
            "verified_reviews_only": self.verified_reviews_only,
        }


@dataclass(frozen=True)
class RetrievedPassage:
    paper: PublicationRecord
    passage: PassageRecord
    bm25_score: float
    semantic_ngram_cosine: float
    rrf_score: float
    citation: CitationWitness
    entity_overlap_score: float = 0.0
    claim_overlap_score: float = 0.0
    equation_overlap_score: float = 0.0


@dataclass
class HardFilterEvidenceRetriever:
    papers: list[PublicationRecord]
    claims: list[ScientificClaim] = field(default_factory=list)
    equations: list[EquationRecord] = field(default_factory=list)
    rrf_k: int = 60
    _by_id: dict[str, PublicationRecord] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._by_id = {p.id: p for p in self.papers}

    def admissible_passages(self, scope: EvidenceScopeFilter) -> list[tuple[PublicationRecord, PassageRecord]]:
        claims_by_paper: dict[str, list[ScientificClaim]] = {}
        for c in self.claims:
            claims_by_paper.setdefault(c.paper_id, []).append(c)

        admissible: list[tuple[PublicationRecord, PassageRecord]] = []
        preprints_allowed = scope.include_preprints and not scope.exclude_preprints

        for paper in self.papers:
            if scope.selected_paper_ids is not None and paper.id not in scope.selected_paper_ids:
                continue
            if scope.exclude_superseded and paper.superseded_by is not None:
                continue
            if not preprints_allowed and paper.publication_type == "preprint":
                continue
            if scope.publication_status is not None:
                norm_statuses = {s.lower() for s in scope.publication_status}
                if paper.publication_type.lower() not in norm_statuses:
                    continue
            if scope.require_experimental and not paper.experimental_evidence:
                continue
            if scope.require_independent_reproduction and paper.independently_reproduced != "yes":
                continue
            if scope.verified_reviews_only and paper.review_status.value != "verified":
                continue

            paper_claims = claims_by_paper.get(paper.id, [])
            if scope.require_registered_host:
                if not any(c.host_id is not None for c in paper_claims):
                    continue
            if scope.require_versioned_dataset:
                if not any(c.dataset_id is not None for c in paper_claims):
                    continue
            if scope.allowed_claim_status is not None and self.claims:
                allowed_upper = {s.upper() for s in scope.allowed_claim_status}
                if not any(
                    c.evidence_class.value.upper() in allowed_upper
                    or (c.independent_validation == "reproduced" and "INDEPENDENTLY_REPRODUCED" in allowed_upper)
                    for c in paper_claims
                ):
                    continue

            for passage in paper.passages:
                if scope.require_source_passage and not passage.text.strip():
                    continue
                if scope.selected_topics is not None:
                    combined_topics = set(paper.topics) | set(passage.topics)
                    if not (combined_topics & scope.selected_topics):
                        continue
                admissible.append((paper, passage))
        return admissible

    def retrieve(
        self,
        query: str,
        scope: EvidenceScopeFilter | None = None,
        top_k: int = 6,
    ) -> list[RetrievedPassage]:
        active_scope = scope or EvidenceScopeFilter()
        pool = self.admissible_passages(active_scope)
        if not pool:
            return []

        q_tokens = _tokenize(query)
        q_token_set = set(q_tokens)
        q_ngrams = _char_ngrams(query, n=4)

        # Channel 1: BM25Okapi over admissible pool only
        doc_tokens = [_tokenize(f"{pap.title} {pas.section} {pas.text}") for pap, pas in pool]
        n_docs = len(pool)
        avgdl = max(sum(len(dt) for dt in doc_tokens) / n_docs, 1.0)
        df: Counter[str] = Counter()
        for dt in doc_tokens:
            for tok in set(dt):
                df[tok] += 1

        k1 = 1.5
        b = 0.75
        bm25_scores = np.zeros(n_docs, dtype=float)
        for idx, dt in enumerate(doc_tokens):
            tf = Counter(dt)
            dl = len(dt)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                freq = tf[qt]
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * (freq * (k1 + 1.0)) / denom
            bm25_scores[idx] = score

        # Channel 2: Character 4-gram cosine similarity
        q_norm = math.sqrt(sum(v * v for v in q_ngrams.values())) or 1.0
        sem_scores = np.zeros(n_docs, dtype=float)
        for idx, (pap, pas) in enumerate(pool):
            d_ngrams = _char_ngrams(f"{pap.title} {pas.text}", n=4)
            d_norm = math.sqrt(sum(v * v for v in d_ngrams.values())) or 1.0
            dot = sum(qv * d_ngrams.get(qk, 0) for qk, qv in q_ngrams.items())
            sem_scores[idx] = dot / (q_norm * d_norm)

        # Channel 3: Scientific entity & topic matching
        ent_scores = np.zeros(n_docs, dtype=float)
        # Channel 4: Registered claim matching
        claim_scores = np.zeros(n_docs, dtype=float)
        # Channel 5: Equation matching
        eq_scores = np.zeros(n_docs, dtype=float)

        claims_by_paper: dict[str, list[ScientificClaim]] = {}
        for c in self.claims:
            if c.superseded_by is None:
                claims_by_paper.setdefault(c.paper_id, []).append(c)
        eqs_by_paper: dict[str, list[EquationRecord]] = {}
        for eq in self.equations:
            for pid in eq.paper_ids:
                eqs_by_paper.setdefault(pid, []).append(eq)

        for idx, (pap, pas) in enumerate(pool):
            ent_tokens = set(_tokenize(" ".join(list(pas.entities) + list(pas.topics) + list(pap.topics) + [pap.id])))
            if ent_tokens and q_token_set:
                ent_scores[idx] = len(ent_tokens & q_token_set) / max(len(q_token_set), 1)

            p_claims = claims_by_paper.get(pap.id, [])
            if p_claims and q_token_set:
                c_toks = set(_tokenize(" ".join(f"{c.id} {c.statement} {c.model_id or ''}" for c in p_claims)))
                claim_scores[idx] = len(c_toks & q_token_set) / max(len(q_token_set), 1)

            p_eqs = eqs_by_paper.get(pap.id, [])
            if p_eqs and q_token_set:
                e_toks = set(_tokenize(" ".join(f"{e.id} {e.name} {e.domain}" for e in p_eqs)))
                eq_scores[idx] = len(e_toks & q_token_set) / max(len(q_token_set), 1)

        def _ranks(scores: np.ndarray) -> np.ndarray:
            order = np.argsort(-scores, kind="mergesort")
            r = np.empty(n_docs, dtype=int)
            r[order] = np.arange(1, n_docs + 1)
            return r

        rrf_scores = (
            1.0 / (self.rrf_k + _ranks(bm25_scores))
            + 1.0 / (self.rrf_k + _ranks(sem_scores))
            + 0.45 / (self.rrf_k + _ranks(ent_scores))
            + 0.45 / (self.rrf_k + _ranks(claim_scores))
            + 0.25 / (self.rrf_k + _ranks(eq_scores))
        )
        final_order = np.argsort(-rrf_scores, kind="mergesort")[:top_k]

        results: list[RetrievedPassage] = []
        for idx in final_order:
            i = int(idx)
            pap, pas = pool[i]
            results.append(
                RetrievedPassage(
                    paper=pap,
                    passage=pas,
                    bm25_score=round(float(bm25_scores[i]), 5),
                    semantic_ngram_cosine=round(float(sem_scores[i]), 5),
                    rrf_score=round(float(rrf_scores[i]), 6),
                    citation=bind_passage_citation(pap, pas),
                    entity_overlap_score=round(float(ent_scores[i]), 5),
                    claim_overlap_score=round(float(claim_scores[i]), 5),
                    equation_overlap_score=round(float(eq_scores[i]), 5),
                )
            )
        return results

    def retrieve_scoped_envelope(
        self,
        query: str,
        scope: EvidenceScopeFilter | None = None,
        top_k: int = 6,
    ) -> dict[str, object]:
        """Section 7.2 structured retrieval contract returning NO_IN_SCOPE_EVIDENCE when eligible pool is empty."""
        active_scope = scope or EvidenceScopeFilter()
        pool = self.admissible_passages(active_scope)
        if not pool:
            return {
                "status": "NO_IN_SCOPE_EVIDENCE",
                "results": [],
                "scope": active_scope.to_dict(),
                "eligible_count": 0,
            }
        hits = self.retrieve(query=query, scope=active_scope, top_k=top_k)
        return {
            "status": "RETRIEVED",
            "results": hits,
            "scope": active_scope.to_dict(),
            "eligible_count": len(pool),
        }
