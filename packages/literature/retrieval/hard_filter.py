"""Hard-Filter Hybrid Passage Retriever inspired directly by enter.grok.me.

Design law from enter.grok.me:
  'All manuscripts searches the registry. A selection is a hard filter, not a ranking boost.
   Topics only narrow this list. A claim cites the passage it came from.'

Stage 1 applies an exact Boolean set-restriction predicate over `EvidenceScopeFilter`.
Stage 2 ranks ONLY admissible passages via BM25Okapi + character 4-gram TF-IDF cosine
similarity fused through Reciprocal Rank Fusion (RRF).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re

import numpy as np

from entermol.core.entities.models import PassageRecord, PublicationRecord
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
    include_preprints: bool = True
    require_experimental: bool = False
    require_independent_reproduction: bool = False
    verified_reviews_only: bool = False


@dataclass(frozen=True)
class RetrievedPassage:
    paper: PublicationRecord
    passage: PassageRecord
    bm25_score: float
    semantic_ngram_cosine: float
    rrf_score: float
    citation: CitationWitness


@dataclass
class HardFilterEvidenceRetriever:
    papers: list[PublicationRecord]
    rrf_k: int = 60
    _by_id: dict[str, PublicationRecord] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._by_id = {p.id: p for p in self.papers}

    def admissible_passages(self, scope: EvidenceScopeFilter) -> list[tuple[PublicationRecord, PassageRecord]]:
        admissible: list[tuple[PublicationRecord, PassageRecord]] = []
        for paper in self.papers:
            if scope.selected_paper_ids is not None and paper.id not in scope.selected_paper_ids:
                continue
            if not scope.include_preprints and paper.publication_type == "preprint":
                continue
            if scope.require_experimental and not paper.experimental_evidence:
                continue
            if scope.require_independent_reproduction and paper.independently_reproduced != "yes":
                continue
            if scope.verified_reviews_only and paper.review_status.value != "verified":
                continue
            for passage in paper.passages:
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
        q_ngrams = _char_ngrams(query, n=4)

        # Stage 2A: BM25Okapi over admissible pool only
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

        # Stage 2B: Character 4-gram cosine similarity (captures chemical/gene/model identifiers like Boltz-2, IC50, TYK2)
        q_norm = math.sqrt(sum(v * v for v in q_ngrams.values())) or 1.0
        sem_scores = np.zeros(n_docs, dtype=float)
        for idx, (pap, pas) in enumerate(pool):
            d_ngrams = _char_ngrams(f"{pap.title} {pas.text}", n=4)
            d_norm = math.sqrt(sum(v * v for v in d_ngrams.values())) or 1.0
            dot = sum(qv * d_ngrams.get(qk, 0) for qk, qv in q_ngrams.items())
            sem_scores[idx] = dot / (q_norm * d_norm)

        # Stage 2C: Reciprocal Rank Fusion
        bm25_order = np.argsort(-bm25_scores, kind="mergesort")
        sem_order = np.argsort(-sem_scores, kind="mergesort")
        bm25_rank = np.empty(n_docs, dtype=int)
        sem_rank = np.empty(n_docs, dtype=int)
        bm25_rank[bm25_order] = np.arange(1, n_docs + 1)
        sem_rank[sem_order] = np.arange(1, n_docs + 1)

        rrf_scores = (1.0 / (self.rrf_k + bm25_rank)) + (1.0 / (self.rrf_k + sem_rank))
        final_order = np.argsort(-rrf_scores, kind="mergesort")[:top_k]

        results: list[RetrievedPassage] = []
        for idx in final_order:
            pap, pas = pool[int(idx)]
            results.append(
                RetrievedPassage(
                    paper=pap,
                    passage=pas,
                    bm25_score=round(float(bm25_scores[idx]), 5),
                    semantic_ngram_cosine=round(float(sem_scores[idx]), 5),
                    rrf_score=round(float(rrf_scores[idx]), 6),
                    citation=bind_passage_citation(pap, pas),
                )
            )
        return results
