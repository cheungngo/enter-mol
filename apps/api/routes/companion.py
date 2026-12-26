"""Companion Q&A, Registry Browse, Connections, Hypotheses, Problems, and Observatory Report routes."""
from __future__ import annotations

from dataclasses import asdict
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from entermol.agents.reporting.observatory import generate_observatory_report
from entermol.api.services.state import get_companion, get_registry
from entermol.core.entities.models import ReasoningMode
from entermol.evidence.contradictions.detector import ContradictionDetector
from entermol.evidence.verification.problem_ledger import ProblemBarLedger, evaluate_pilot_formula
from entermol.literature.retrieval.hard_filter import EvidenceScopeFilter
from entermol.registry.licenses.checker import summarize_commercial_readiness
from entermol.visualization.graphs.cytoscape import export_cytoscape_elements

router = APIRouter(prefix="/api/v1", tags=["companion"])


class AskRequest(BaseModel):
    question: str
    mode: ReasoningMode = ReasoningMode.GROUNDED
    selected_paper_ids: list[str] | None = None
    selected_topics: list[str] | None = None
    include_preprints: bool = True
    require_experimental: bool = False
    require_independent_reproduction: bool = False
    top_k: int = Field(default=5, ge=1, le=20)


class PilotRecalcRequest(BaseModel):
    hypothesis_id: str
    parameters: dict[str, float] = Field(default_factory=dict)


@router.get("/health")
def health() -> dict[str, object]:
    reg = get_registry()
    return {"status": "ok", "integrity": reg.verify_integrity()}


@router.get("/registry/summary")
def registry_summary() -> dict[str, object]:
    reg = get_registry()
    return {
        "papers": [p.model_dump() for p in reg.papers.values()],
        "models": [m.model_dump() for m in reg.models.values()],
        "datasets": [d.model_dump() for d in reg.datasets.values()],
        "claims": [c.model_dump() for c in reg.claims.values()],
        "equations": [e.model_dump() for e in reg.equations.values()],
        "licenses": summarize_commercial_readiness(reg.models),
    }


@router.post("/ask")
def ask_companion(req: AskRequest) -> dict[str, object]:
    companion = get_companion()
    scope = EvidenceScopeFilter(
        selected_paper_ids=frozenset(req.selected_paper_ids) if req.selected_paper_ids is not None else None,
        selected_topics=frozenset(req.selected_topics) if req.selected_topics is not None else None,
        include_preprints=req.include_preprints,
        require_experimental=req.require_experimental,
        require_independent_reproduction=req.require_independent_reproduction,
    )
    ans = companion.ask(question=req.question, mode=req.mode, scope=scope, top_k=req.top_k)
    return {
        "mode": ans.mode.value,
        "question": ans.question,
        "scope_summary": ans.scope_summary,
        "answer_markdown": ans.answer_markdown,
        "citations": [asdict(c) for c in ans.citations],
        "surfaced_claim_ids": ans.surfaced_claim_ids,
        "contradictions_flagged": ans.contradictions_flagged,
        "unresolved_problem_ids": ans.unresolved_problem_ids,
        "bar_increment": ans.bar_increment,
        "review": asdict(ans.review),
    }


@router.get("/connections")
def connections_graph() -> dict[str, object]:
    reg = get_registry()
    return {
        "notice": "A line is not permission to treat one paper's claim as another's premise. Purple edges mark Emergence proposals (BAR_INCREMENT = 0).",
        "cytoscape": export_cytoscape_elements(reg),
        "contradictions": [asdict(c) for c in ContradictionDetector().detect(list(reg.claims.values()))],
    }


@router.get("/problems")
def open_problems() -> dict[str, object]:
    reg = get_registry()
    return {
        "notice": "Filled segments count narrower established results; muted segments record non-counting work; the terminal bar of every unsolved problem stays EMPTY.",
        "problems": ProblemBarLedger(list(reg.problems.values())).summary(),
    }


@router.get("/hypotheses")
def list_hypotheses() -> dict[str, object]:
    reg = get_registry()
    cards = []
    for hyp in reg.hypotheses.values():
        d = hyp.model_dump()
        d["default_pilot"] = evaluate_pilot_formula(hyp)
        cards.append(d)
    return {"hypotheses": cards}


@router.post("/hypotheses/recalculate")
def recalculate_hypothesis_pilot(req: PilotRecalcRequest) -> dict[str, object]:
    reg = get_registry()
    if req.hypothesis_id not in reg.hypotheses:
        raise HTTPException(status_code=404, detail=f"Unknown hypothesis_id {req.hypothesis_id!r}")
    return evaluate_pilot_formula(reg.hypotheses[req.hypothesis_id], req.parameters)


@router.get("/reports/observatory")
def observatory_report(period: str = "2025–2026") -> dict[str, str]:
    reg = get_registry()
    return {"period": period, "markdown": generate_observatory_report(reg, period=period)}
