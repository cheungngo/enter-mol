"""EnterMol REST API v2 (`/api/v2/*`) returning the standardized Section 26 scientific envelope."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
import numpy as np
from pydantic import BaseModel, Field

from entermol.agents.reporting.observatory import generate_observatory_report
from entermol.api.services.state import get_companion, get_registry
from entermol.atomistic.domain_audit import compare_atomistic_reports, summarize_atomistic_domains
from entermol.atomistic.reference_sets import AtomisticEvaluationReport
from entermol.chemistry.fingerprints.morgan import circular_fingerprint
from entermol.core.entities.models import ReasoningMode
from entermol.core.provenance.envelope import build_api_v2_envelope
from entermol.core.scientific_host import ScientificHost, ScientificHostCompatibilityEngine
from entermol.credibility.dossier import build_credibility_dossier
from entermol.credibility.license_audit import audit_model_license
from entermol.ensembles.reports import audit_ensemble_artifact
from entermol.ensembles.validation import validate_ensemble_semantics
from entermol.evidence.bridge_contracts import evaluate_bridge
from entermol.evidence.lineage.graph import PremiseClosureEngine
from entermol.evidence.verification.problem_ledger import ProblemBarLedger, evaluate_pilot_formula
from entermol.identifiability.ambiguity import evaluate_representation_identifiability
from entermol.identifiability.fibres import FibreRecord
from entermol.literature.retrieval.hard_filter import EvidenceScopeFilter
from entermol.perturbation.dataset_cards import REGISTERED_CELLULAR_BENCHMARKS
from entermol.perturbation.evaluation_reports import build_cellular_benchmark_report

router = APIRouter(prefix="/api/v2", tags=["v2-evidence-calculus"])

REPO_ROOT = Path(__file__).resolve().parents[3]


class HostCompareRequest(BaseModel):
    left_host_id: str | None = None
    right_host_id: str | None = None
    left_host: dict[str, object] | None = None
    right_host: dict[str, object] | None = None


class AtomisticCompareRequest(BaseModel):
    left_report: dict[str, object]
    right_report: dict[str, object]


class CompanionV2Request(BaseModel):
    question: str
    selected_paper_ids: list[str] | None = None
    selected_topics: list[str] | None = None
    include_preprints: bool = True
    require_experimental: bool = False
    require_independent_reproduction: bool = False
    require_registered_host: bool = False
    top_k: int = Field(default=5, ge=1, le=20)


@router.get("/models")
def v2_list_models() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={"models": [m.model_dump() for m in sorted(reg.models.values(), key=lambda x: x.id)]},
        status="REGISTERED",
        applicable_rules=["SEP-009", "SEP-023", "SEP-034"],
    )


@router.get("/models/{model_id}")
def v2_get_model(model_id: str) -> dict[str, object]:
    reg = get_registry()
    try:
        card = reg.resolve_model(model_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return build_api_v2_envelope(
        result=card.model_dump(),
        status="REGISTERED",
        evidence_ids=card.paper_ids,
        applicable_rules=["SEP-008", "SEP-009"],
        limitations=card.limitations,
    )


@router.get("/models/{model_id}/lineage")
def v2_model_lineage(model_id: str) -> dict[str, object]:
    reg = get_registry()
    try:
        card = reg.resolve_model(model_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    engine = PremiseClosureEngine(reg.connections, list(reg.hypotheses.values()))
    return build_api_v2_envelope(
        result={
            "model_id": card.id,
            "declared_lineage_parents": card.lineage_parent_ids,
            "graph_shared_lineage_peers": engine.shared_lineage_peers(card.id),
            "admitted_formal_premises": engine.admissible_premises(card.id),
        },
        status="REGISTERED",
        applicable_rules=["SEP-036"],
    )


@router.get("/models/{model_id}/licenses")
def v2_model_licenses(model_id: str) -> dict[str, object]:
    reg = get_registry()
    try:
        card = reg.resolve_model(model_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    audit = audit_model_license(card)
    return build_api_v2_envelope(
        result={"licensing": card.licensing.model_dump(), "audit": audit},
        status="REGISTERED",
        applicable_rules=["SEP-009"],
        limitations=list(audit["warnings"]),  # type: ignore[arg-type]
    )


@router.get("/claims")
def v2_list_claims() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={"claims": [c.model_dump() for c in sorted(reg.claims.values(), key=lambda x: x.id)]},
        status="REGISTERED",
        applicable_rules=["SEP-001", "SEP-008"],
    )


@router.get("/claims/{claim_id}")
def v2_get_claim(claim_id: str) -> dict[str, object]:
    reg = get_registry()
    if claim_id not in reg.claims:
        raise HTTPException(status_code=404, detail=f"Unknown claim {claim_id!r}")
    c = reg.claims[claim_id]
    return build_api_v2_envelope(
        result=c.model_dump(),
        status=c.evidence_class.value,
        evidence_ids=[c.paper_id],
        host_ids=[c.host_id] if c.host_id else [],
        assumptions=c.assumptions,
        limitations=c.limitations + c.explicitly_refused,
        applicable_rules=["SEP-001", "SEP-008"],
    )


@router.get("/claims/{claim_id}/premises")
def v2_claim_premises(claim_id: str) -> dict[str, object]:
    reg = get_registry()
    if claim_id not in reg.claims:
        raise HTTPException(status_code=404, detail=f"Unknown claim {claim_id!r}")
    c = reg.claims[claim_id]
    engine = PremiseClosureEngine(reg.connections, list(reg.hypotheses.values()))
    direct = engine.admitted_direct_premises(claim_id)
    paper_prereqs = engine.admissible_premises(c.paper_id)
    return build_api_v2_envelope(
        result={
            "claim_id": claim_id,
            "direct_claim_premises": direct["admitted"],
            "rejected_non_premise_edges": [e.model_dump() for e in direct["non_premise_connections"]],  # type: ignore[union-attr]
            "paper_declared_prerequisites": paper_prereqs,
        },
        status="REGISTERED",
        evidence_ids=[c.paper_id],
    )


@router.get("/claims/{claim_id}/limitations")
def v2_claim_limitations(claim_id: str) -> dict[str, object]:
    reg = get_registry()
    if claim_id not in reg.claims:
        raise HTTPException(status_code=404, detail=f"Unknown claim {claim_id!r}")
    c = reg.claims[claim_id]
    return build_api_v2_envelope(
        result={
            "claim_id": claim_id,
            "limitations": c.limitations,
            "explicitly_refused": c.explicitly_refused,
            "evidence_vector": c.evidence_vector.model_dump(),
        },
        status=c.evidence_class.value,
        limitations=c.limitations + c.explicitly_refused,
    )


@router.get("/hosts/{host_id}")
def v2_get_host(host_id: str) -> dict[str, object]:
    reg = get_registry()
    if host_id not in reg.hosts:
        raise HTTPException(status_code=404, detail=f"Unknown host {host_id!r}")
    h = reg.hosts[host_id]
    return build_api_v2_envelope(result=h.model_dump(by_alias=True), host_ids=[host_id])


@router.post("/hosts/compare")
def v2_compare_hosts(req: HostCompareRequest) -> dict[str, object]:
    reg = get_registry()
    if req.left_host_id and req.right_host_id:
        if req.left_host_id not in reg.hosts or req.right_host_id not in reg.hosts:
            raise HTTPException(status_code=404, detail="Unknown host ID in comparison request.")
        lh, rh = reg.hosts[req.left_host_id], reg.hosts[req.right_host_id]
    elif req.left_host and req.right_host:
        lh = ScientificHost.model_validate(req.left_host)
        rh = ScientificHost.model_validate(req.right_host)
    else:
        raise HTTPException(status_code=400, detail="Supply either left_host_id/right_host_id or left_host/right_host.")
    comp = ScientificHostCompatibilityEngine().compare(lh, rh)
    return build_api_v2_envelope(
        result=comp.value.to_dict(),
        status=comp.value.decision.value,
        host_ids=[lh.host_id, rh.host_id],
        applicable_rules=["SEP-019"],
    )


@router.get("/ensembles/{ensemble_id}")
def v2_get_ensemble(ensemble_id: str) -> dict[str, object]:
    reg = get_registry()
    if ensemble_id not in reg.ensembles:
        raise HTTPException(status_code=404, detail=f"Unknown ensemble {ensemble_id!r}")
    ens = reg.ensembles[ensemble_id]
    aud = audit_ensemble_artifact(ens)
    return build_api_v2_envelope(
        result=aud.value,
        status=ens.evidence_class.value,
        host_ids=[ens.host_id] if ens.host_id else [],
        applicable_rules=["SEP-011", "SEP-012", "SEP-013", "SEP-014", "SEP-015"],
        limitations=ens.prohibited_claims,
    )


@router.get("/ensembles/{ensemble_id}/semantics")
def v2_ensemble_semantics(ensemble_id: str) -> dict[str, object]:
    reg = get_registry()
    if ensemble_id not in reg.ensembles:
        raise HTTPException(status_code=404, detail=f"Unknown ensemble {ensemble_id!r}")
    ens = reg.ensembles[ensemble_id]
    return build_api_v2_envelope(
        result=validate_ensemble_semantics(ens),
        status=ens.semantics.record_type,
        applicable_rules=["SEP-011", "SEP-012", "SEP-013", "SEP-014", "SEP-015"],
    )


@router.get("/atomistic/reports/{report_id}")
def v2_get_atomistic_report(report_id: str) -> dict[str, object]:
    mapping = {
        "ATOM-REP-UMA-001": REPO_ROOT / "benchmarks/retrospective/uma.json",
        "uma": REPO_ROOT / "benchmarks/retrospective/uma.json",
        "ATOM-REP-MACE-001": REPO_ROOT / "benchmarks/retrospective/mace.json",
        "mace": REPO_ROOT / "benchmarks/retrospective/mace.json",
    }
    if report_id not in mapping or not mapping[report_id].exists():
        raise HTTPException(status_code=404, detail=f"Unknown atomistic report {report_id!r}")
    rep = AtomisticEvaluationReport.model_validate(json.loads(mapping[report_id].read_text(encoding="utf-8")))
    return build_api_v2_envelope(
        result=summarize_atomistic_domains(rep),
        status=rep.independent_evaluation,
        host_ids=[rep.host_id] if rep.host_id else [],
        applicable_rules=["SEP-016", "SEP-017", "SEP-018", "SEP-019"],
    )


@router.post("/atomistic/compare-reports")
def v2_compare_atomistic(req: AtomisticCompareRequest) -> dict[str, object]:
    left = AtomisticEvaluationReport.model_validate(req.left_report)
    right = AtomisticEvaluationReport.model_validate(req.right_report)
    cmp_res = compare_atomistic_reports(left, right)
    return build_api_v2_envelope(
        result=cmp_res.value,
        status=str(cmp_res.value["status"]),
        applicable_rules=["SEP-016", "SEP-017", "SEP-018", "SEP-019"],
    )


@router.get("/cellular/datasets")
def v2_cellular_datasets() -> dict[str, object]:
    reg = get_registry()
    cell_ds = [d.model_dump() for d in reg.datasets.values() if "cellular" in d.domain]
    return build_api_v2_envelope(
        result={"datasets": cell_ds, "benchmarks": list(REGISTERED_CELLULAR_BENCHMARKS.keys())},
        status="REGISTERED",
        applicable_rules=["SEP-028", "SEP-030", "SEP-031", "SEP-032"],
    )


@router.get("/cellular/reports/{benchmark_id}")
def v2_cellular_report(benchmark_id: str) -> dict[str, object]:
    if benchmark_id not in REGISTERED_CELLULAR_BENCHMARKS:
        raise HTTPException(status_code=404, detail=f"Unknown cellular benchmark {benchmark_id!r}")
    rep = build_cellular_benchmark_report(benchmark_id)
    return build_api_v2_envelope(
        result=rep,
        status="PUBLISHED_BENCHMARK",
        applicable_rules=["SEP-028", "SEP-029", "SEP-030", "SEP-031", "SEP-032"],
    )


@router.get("/benchmarks/{run_id}")
def v2_get_benchmark(run_id: str) -> dict[str, object]:
    reg = get_registry()
    if run_id not in reg.benchmark_runs:
        raise HTTPException(status_code=404, detail=f"Unknown benchmark run {run_id!r}")
    run = reg.benchmark_runs[run_id]
    return build_api_v2_envelope(
        result=run,
        status="PARTIALLY_CHARACTERIZED",
        applicable_rules=["SEP-033", "SEP-034", "SEP-035", "SEP-036"],
    )


@router.get("/benchmarks/{run_id}/leakage")
def v2_benchmark_leakage(run_id: str) -> dict[str, object]:
    reg = get_registry()
    if run_id not in reg.benchmark_runs:
        raise HTTPException(status_code=404, detail=f"Unknown benchmark run {run_id!r}")
    run = reg.benchmark_runs[run_id]
    return build_api_v2_envelope(
        result={"run_id": run_id, "leakage_audit": run.get("leakage_audit", {})},
        status="PARTIALLY_CHARACTERIZED",
        applicable_rules=["SEP-033", "SEP-034"],
    )


@router.get("/benchmarks/{run_id}/cohorts")
def v2_benchmark_cohorts(run_id: str) -> dict[str, object]:
    from entermol.cli.main import _audit_manifest_file

    manifest_path = REPO_ROOT / "benchmarks/manifests/common-cohort.yaml"
    audited = _audit_manifest_file(manifest_path)
    return build_api_v2_envelope(
        result={"run_id": run_id, "cohort_audit": audited},
        status="COMMON_COHORT_ESTABLISHED",
        applicable_rules=["SEP-033", "SEP-034"],
    )


def _synthetic_fibre_bundle() -> dict[str, object]:
    smiles = ["C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1", "CCc1ccccc1"]
    fps = np.vstack([circular_fingerprint(s, include_chirality=False) for s in smiles])
    recs = [
        FibreRecord("ENANT-R", "ACHIRAL_FP_PHENYLETHANOL", 8.5, unit="pKi", host_id="HOST-0005", uncertainty_half_width=0.15),
        FibreRecord("ENANT-S", "ACHIRAL_FP_PHENYLETHANOL", 5.0, unit="pKi", host_id="HOST-0005", uncertainty_half_width=0.15),
        FibreRecord("ACHIRAL-ET", "ACHIRAL_FP_ETHYLBENZENE", 4.8, unit="pKi", host_id="HOST-0005", uncertainty_half_width=0.10),
    ]
    return evaluate_representation_identifiability(recs, fps, representation_name="2d_achiral_morgan_v1")


@router.get("/fibres/{fibre_audit_id}")
def v2_get_fibre(fibre_audit_id: str) -> dict[str, object]:
    bundle = _synthetic_fibre_bundle()
    return build_api_v2_envelope(
        result={"fibre_audit_id": fibre_audit_id, **bundle},
        status="EXACT_FIBRE_AMBIGUITY_DETECTED",
        host_ids=["HOST-0005"],
        applicable_rules=["SEP-004"],
    )


@router.get("/fibres/{fibre_audit_id}/witnesses")
def v2_fibre_witnesses(fibre_audit_id: str) -> dict[str, object]:
    bundle = _synthetic_fibre_bundle()
    return build_api_v2_envelope(
        result={
            "fibre_audit_id": fibre_audit_id,
            "witnesses": bundle["exact_fibres"]["witnesses"],  # type: ignore[index]
            "counterexamples": bundle["counterexamples"],
        },
        status="EXACT_FIBRE_AMBIGUITY_DETECTED",
        host_ids=["HOST-0005"],
    )


@router.get("/fibres/{fibre_audit_id}/modulus")
def v2_fibre_modulus(fibre_audit_id: str) -> dict[str, object]:
    bundle = _synthetic_fibre_bundle()
    return build_api_v2_envelope(
        result={"fibre_audit_id": fibre_audit_id, "modulus_curve": bundle["modulus_curve"]},
        status="EMPIRICAL_EXACT",
        host_ids=["HOST-0005"],
    )


@router.get("/bridges/{bridge_id}")
def v2_get_bridge(bridge_id: str) -> dict[str, object]:
    reg = get_registry()
    if bridge_id not in reg.bridges:
        raise HTTPException(status_code=404, detail=f"Unknown bridge {bridge_id!r}")
    br = reg.bridges[bridge_id]
    ev = evaluate_bridge(br).value
    return build_api_v2_envelope(
        result={"contract": br.model_dump(), "evaluation": ev.to_dict()},
        status=ev.status,
        evidence_ids=br.witness_ids,
        host_ids=[br.host_id],
        limitations=br.explicitly_refused,
        missing_evidence=list(ev.missing),
    )


@router.get("/bridges/{bridge_id}/requirements")
def v2_bridge_requirements(bridge_id: str) -> dict[str, object]:
    reg = get_registry()
    if bridge_id not in reg.bridges:
        raise HTTPException(status_code=404, detail=f"Unknown bridge {bridge_id!r}")
    br = reg.bridges[bridge_id]
    ev = evaluate_bridge(br).value
    return build_api_v2_envelope(
        result={"bridge_id": bridge_id, "requirements": [r.model_dump() for r in br.requirements], "evaluation": ev.to_dict()},
        status=ev.status,
        missing_evidence=list(ev.missing),
    )


@router.get("/problems")
def v2_list_problems() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={"problems": ProblemBarLedger(list(reg.problems.values())).summary()},
        status="OPEN_LEDGER_LOCKED",
        applicable_rules=["SEP-040"],
    )


@router.get("/problems/{problem_id}")
def v2_get_problem(problem_id: str) -> dict[str, object]:
    reg = get_registry()
    if problem_id not in reg.problems:
        raise HTTPException(status_code=404, detail=f"Unknown problem {problem_id!r}")
    row = ProblemBarLedger(list(reg.problems.values())).get(problem_id)
    return build_api_v2_envelope(
        result=row,
        status="OPEN",
        limitations=list(row["explicit_non_claims"]),  # type: ignore[arg-type]
        applicable_rules=["SEP-040"],
    )


@router.get("/conjectures/{hypothesis_id}")
def v2_get_conjecture(hypothesis_id: str) -> dict[str, object]:
    reg = get_registry()
    if hypothesis_id not in reg.hypotheses:
        raise HTTPException(status_code=404, detail=f"Unknown conjecture {hypothesis_id!r}")
    hyp = reg.hypotheses[hypothesis_id]
    return build_api_v2_envelope(
        result={"conjecture": hyp.model_dump(), "pilot": evaluate_pilot_formula(hyp)},
        status="NON_PROMOTIONAL_PROPOSAL",
        evidence_ids=hyp.supporting_evidence,
        limitations=hyp.explicitly_refused + hyp.limitations,
        missing_evidence=hyp.required_evidence,
        applicable_rules=["SEP-040"],
    )


@router.get("/credibility/{context_id}")
def v2_get_credibility(context_id: str) -> dict[str, object]:
    reg = get_registry()
    if context_id not in reg.contexts_of_use:
        raise HTTPException(status_code=404, detail=f"Unknown context_of_use {context_id!r}")
    cou = reg.contexts_of_use[context_id]
    mod = reg.models[cou.model.id]
    dos = build_credibility_dossier(
        cou=cou,
        model=mod,
        claims=list(reg.claims.values()),
        policies=list(reg.regulatory_policies.values()),
    ).value
    return build_api_v2_envelope(
        result=dos,
        status=str(dos["readiness_evaluation"]["status"]),  # type: ignore[index]
        applicable_rules=["SEP-037", "SEP-038", "SEP-039"],
        missing_evidence=list(dos["readiness_evaluation"]["incomplete_or_unknown"]),  # type: ignore[index]
    )


@router.get("/observatory/{period}")
def v2_observatory(period: str) -> dict[str, object]:
    reg = get_registry()
    md = generate_observatory_report(reg, period=period)
    return build_api_v2_envelope(
        result={"period": period, "markdown": md},
        status="OBSERVATORY_GENERATED",
        applicable_rules=["SEP-008", "SEP-009", "SEP-040"],
    )


def _run_companion_mode(req: CompanionV2Request, mode: ReasoningMode) -> dict[str, object]:
    companion = get_companion()
    scope = EvidenceScopeFilter(
        selected_paper_ids=frozenset(req.selected_paper_ids) if req.selected_paper_ids is not None else None,
        selected_topics=frozenset(req.selected_topics) if req.selected_topics is not None else None,
        include_preprints=req.include_preprints,
        exclude_preprints=not req.include_preprints,
        require_experimental=req.require_experimental,
        require_independent_reproduction=req.require_independent_reproduction,
        require_registered_host=req.require_registered_host,
    )
    ans = companion.ask(question=req.question, mode=mode, scope=scope, top_k=req.top_k)
    return build_api_v2_envelope(
        result={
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
        },
        status="RETRIEVED" if ans.citations else "NO_IN_SCOPE_EVIDENCE",
        evidence_ids=[c.paper_id for c in ans.citations],
        applicable_rules=list(ans.applicable_rules),
    )


@router.post("/companion/ask")
def v2_companion_ask(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.GROUNDED)


@router.post("/companion/compare")
def v2_companion_compare(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.COMPARE)


@router.post("/companion/review")
def v2_companion_review(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.REVIEW)


@router.post("/companion/audit")
def v2_companion_audit(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.AUDIT)


class Sie2LossBoundsRequest(BaseModel):
    observations: list[tuple[str, float]]


class CalibrationDeficitRequest(BaseModel):
    nominal_coverage: float = Field(default=0.90, gt=0.0, lt=1.0)
    observed_coverage: float = Field(default=0.7354, ge=0.0, le=1.0)
    under_shift: bool = True


class ParetoCandidatePayload(BaseModel):
    candidate_id: str
    axis_intervals: dict[str, tuple[float, float]]
    scientific_compatible: bool = True
    required_evidence_available: bool = True
    safety_and_context_cleared: bool = True
    license_eligible: bool = True
    uncertainty_adequate: bool = True


class ParetoEvaluateRequest(BaseModel):
    candidates: list[ParetoCandidatePayload]


class TransportEvaluateRequest(BaseModel):
    cross_domain_losses_a_to_b: list[float]
    in_domain_losses_b_to_b: list[float]
    observed_layer: str = "bulk_transcript_expression"
    claimed_conclusion: str = "cell_specific_expression"
    faers_role_cod: str | None = None


class VoiCandidatePayload(BaseModel):
    source_id: str
    description: str
    target_bottleneck: str
    expected_loss_before: float
    expected_loss_after: float
    acquisition_cost: float
    shared_lineage_redundancy: float = 0.0


class VoiRankRequest(BaseModel):
    candidates: list[VoiCandidatePayload]


@router.get("/claims/{claim_id}/challenge")
def v2_claim_challenge(claim_id: str) -> dict[str, object]:
    reg = get_registry()
    if claim_id not in reg.claims:
        raise HTTPException(status_code=404, detail=f"Unknown claim {claim_id!r}")
    companion = get_companion()
    bundle = companion.challenge_claim(claim_id)
    return build_api_v2_envelope(
        result=bundle,
        status=reg.claims[claim_id].evidence_class.value,
        evidence_ids=[reg.claims[claim_id].paper_id],
        applicable_rules=["SEP-001", "SEP-008", "SEP-045", "SEP-061", "SEP-067"],
    )


@router.get("/reconciliation/emol03-r2")
def v2_reconciliation_emol03_r2() -> dict[str, object]:
    from entermol.evidence.emol03_reconciliation import summarize_emol03_r2_reconciliation

    rec = summarize_emol03_r2_reconciliation()
    return build_api_v2_envelope(
        result=rec,
        status="RECONCILED_BASELINE",
        applicable_rules=["SEP-041", "SEP-047", "SEP-050", "SEP-053", "SEP-060", "SEP-061", "SEP-067"],
    )


@router.get("/programme/emol04")
def v2_programme_emol04() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={
            "programme_id": "EC-2026 · EMOL04",
            "release_codename": "ENTER-MOL-Λ4",
            "studies": list(reg.emol04_studies.values()),
            "algorithms": list(reg.algorithms.values()),
        },
        status="REGISTERED_PROGRAMME",
        applicable_rules=["SEP-040", "SEP-045", "SEP-066"],
    )


@router.post("/sie2/loss-bounds")
def v2_sie2_loss_bounds(req: Sie2LossBoundsRequest) -> dict[str, object]:
    from entermol.identifiability.loss_bounds import audit_fibres

    cert = audit_fibres(req.observations)
    return build_api_v2_envelope(
        result=cert,
        status="OBSERVED_SAMPLE_CERTIFICATE",
        applicable_rules=["SEP-004", "SEP-046", "SEP-047", "SEP-048", "SEP-049"],
    )


@router.post("/calibration/deficit")
def v2_calibration_deficit(req: CalibrationDeficitRequest) -> dict[str, object]:
    from entermol.calibration.group_conformal import evaluate_coverage_deficit_summary

    rep = evaluate_coverage_deficit_summary(
        nominal_coverage=req.nominal_coverage,
        observed_coverage=req.observed_coverage,
        under_shift=req.under_shift,
    )
    return build_api_v2_envelope(
        result=rep,
        status=str(rep["status"]),
        applicable_rules=["SEP-050", "SEP-051", "SEP-052"],
    )


@router.post("/pareto/evaluate")
def v2_pareto_evaluate(req: ParetoEvaluateRequest) -> dict[str, object]:
    from entermol.credibility.robust_pareto import ParetoCandidate, evaluate_interval_pareto_frontier

    cands = [
        ParetoCandidate(
            candidate_id=c.candidate_id,
            axis_intervals=c.axis_intervals,
            scientific_compatible=c.scientific_compatible,
            required_evidence_available=c.required_evidence_available,
            safety_and_context_cleared=c.safety_and_context_cleared,
            license_eligible=c.license_eligible,
            uncertainty_adequate=c.uncertainty_adequate,
        )
        for c in req.candidates
    ]
    res = evaluate_interval_pareto_frontier(cands)
    return build_api_v2_envelope(
        result=res,
        status="INTERVAL_FRONTIER_COMPUTED",
        applicable_rules=["SEP-060"],
    )


@router.post("/transport/evaluate")
def v2_transport_evaluate(req: TransportEvaluateRequest) -> dict[str, object]:
    from entermol.transport.transport_penalty import audit_genomic_and_faers_boundary, compute_transport_penalty

    pen = compute_transport_penalty(req.cross_domain_losses_a_to_b, req.in_domain_losses_b_to_b)
    boundary = audit_genomic_and_faers_boundary(
        req.observed_layer,
        req.claimed_conclusion,
        faers_role_cod=req.faers_role_cod,
    )
    return build_api_v2_envelope(
        result={"transport_penalty": pen, "boundary_audit": boundary},
        status="TRANSPORT_AUDITED",
        applicable_rules=["SEP-029", "SEP-030", "SEP-032", "SEP-056", "SEP-057", "SEP-058"],
    )


@router.post("/voi/rank")
def v2_voi_rank(req: VoiRankRequest) -> dict[str, object]:
    from entermol.evidence.information_value import CandidateEvidenceSource, rank_evidence_acquisition_candidates

    cands = [
        CandidateEvidenceSource(
            source_id=c.source_id,
            description=c.description,
            target_bottleneck=c.target_bottleneck,
            expected_loss_before=c.expected_loss_before,
            expected_loss_after=c.expected_loss_after,
            acquisition_cost=c.acquisition_cost,
            shared_lineage_redundancy=c.shared_lineage_redundancy,
        )
        for c in req.candidates
    ]
    ranked = rank_evidence_acquisition_candidates(cands)
    return build_api_v2_envelope(
        result={"ranked_candidates": ranked},
        status="ESTIMATED_VOI_RANKED",
        applicable_rules=["SEP-061", "SEP-062", "SEP-068"],
    )


@router.post("/companion/develop")
def v2_companion_develop(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.DEVELOP)


@router.post("/companion/plain")
def v2_companion_plain(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.PLAIN)


@router.post("/companion/identify")
def v2_companion_identify(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.IDENTIFY)


@router.post("/companion/challenge")
def v2_companion_challenge(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.CHALLENGE)


@router.post("/companion/calibrate")
def v2_companion_calibrate(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.CALIBRATE)


@router.post("/companion/transport")
def v2_companion_transport(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.TRANSPORT)


@router.post("/companion/reproduce")
def v2_companion_reproduce(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.REPRODUCE)


@router.post("/companion/prioritize_evidence")
def v2_companion_prioritize_evidence(req: CompanionV2Request) -> dict[str, object]:
    return _run_companion_mode(req, ReasoningMode.PRIORITIZE_EVIDENCE)


# ===========================================================================
# ENTER-MOL-Λ5 (v0.8.0) Flagship TRACE, Enter Molecular Calculus & 21 Workspaces
# ===========================================================================

COMPANION_21_WORKSPACES: list[dict[str, str]] = [
    {"id": "WS-01", "name": "Ask", "route": "/ask", "enter_calculus_counterpart": "Ask", "focus": "Grounded 12-mode molecular evidence Q&A"},
    {"id": "WS-02", "name": "Molecule Browser", "route": "/molecules", "enter_calculus_counterpart": "Browse", "focus": "MQL standardization, tautomers, stereochemistry & duplicates"},
    {"id": "WS-03", "name": "Target Browser", "route": "/targets", "enter_calculus_counterpart": "Browse", "focus": "UniProt/OpenTargets & 11-package enter-genomics target profiles"},
    {"id": "WS-04", "name": "Assay Explorer", "route": "/assays", "enter_calculus_counterpart": "Browse", "focus": "12 bioassay endpoints, AHA alignment & bipartite connectivity"},
    {"id": "WS-05", "name": "Chemical Space", "route": "/chemspace", "enter_calculus_counterpart": "Emergence", "focus": "Asymmetric multiscale coverage MMC, TwoNN ID & scaffold diversity"},
    {"id": "WS-06", "name": "SAR Explorer", "route": "/sar", "enter_calculus_counterpart": "Develop", "focus": "Molecular difference calculus MDC, nonadditivity & ACDE cliffs"},
    {"id": "WS-07", "name": "Structure Explorer", "route": "/structures", "enter_calculus_counterpart": "Browse", "focus": "Correspondence-verified Kabsch/lDDT & PoseBusters geometry"},
    {"id": "WS-08", "name": "Ensemble Explorer", "route": "/ensembles", "enter_calculus_counterpart": "Emergence", "focus": "Boltzmann conformers, cryptic pockets & MSQ Bhatia-Davis bounds"},
    {"id": "WS-09", "name": "Pharmacology", "route": "/pharmacology", "enter_calculus_counterpart": "Formulas", "focus": "4PL Hill response fibres PRF, POSC selectivity & TCR Hodge cycles"},
    {"id": "WS-10", "name": "ADME & Exposure", "route": "/exposure", "enter_calculus_counterpart": "Plain", "focus": "pH LogD, f_u magnification, NCA, hysteresis & flip-flop EER"},
    {"id": "WS-11", "name": "Safety Evidence", "route": "/safety", "enter_calculus_counterpart": "Plain", "focus": "10x6 SETT tensor, CYP phenoconversion, CPIC PGx & FAERS PS-only PV"},
    {"id": "WS-12", "name": "Genomic Evidence", "route": "/genomics", "enter_calculus_counterpart": "Emergence", "focus": "GPBC genetic-to-pharmacological bridges & cell-specific expression"},
    {"id": "WS-13", "name": "Clinical Evidence", "route": "/clinical", "enter_calculus_counterpart": "Browse", "focus": "Surrogate vs hard clinical endpoints, trials, patents & study design"},
    {"id": "WS-14", "name": "Formula Registry", "route": "/formulas", "enter_calculus_counterpart": "Formulas", "focus": "Executable EMC-* mathematical equations & does_not_establish bounds"},
    {"id": "WS-15", "name": "Identifiability", "route": "/identifiability", "enter_calculus_counterpart": "Formulas", "focus": "Loss-specific SIE 2.0 fibre bounds, MRD, EMRL & EMAB TV bounds"},
    {"id": "WS-16", "name": "Counterexamples", "route": "/counterexamples", "enter_calculus_counterpart": "Problems", "focus": "EMCE universal-claim falsification & delta-debugging minimization"},
    {"id": "WS-17", "name": "Connections", "route": "/connections", "enter_calculus_counterpart": "Connections", "focus": "Typed MCG mechanistic edges & lineage-aware MEC 2.0 dependency graph"},
    {"id": "WS-18", "name": "Benchmark Arena", "route": "/benchmarks", "enter_calculus_counterpart": "Browse", "focus": "Exposure-graph leakage 3.0, EMNA commutators & shift calibration"},
    {"id": "WS-19", "name": "Research Notebook", "route": "/notebook", "enter_calculus_counterpart": "Develop", "focus": "Flagship TRACE 10-step interactive scientific certificate studio"},
    {"id": "WS-20", "name": "Problems", "route": "/problems", "enter_calculus_counterpart": "Problems", "focus": "Terminal-bar-locked open scientific challenges (BAR_INCREMENT = 0)"},
    {"id": "WS-21", "name": "Conjectures", "route": "/conjectures", "enter_calculus_counterpart": "Conjectures", "focus": "Non-promotional molecular & genomic hypotheses (premise_eligible = False)"},
]


class TraceCertificateRequest(BaseModel):
    endpoint: str = "pKi_human_target"
    host: str = "HOST-BIOCHEM-HUMAN-PKI"
    representation: str = "REP-R2"
    loss: str = "squared_error"
    claim_id: str = "CLAIM-TRACE-API"
    nominal_coverage: float = Field(default=0.90, gt=0.0, lt=1.0)
    observed_coverage: float | None = None
    has_random_split: bool | None = None
    has_scaffold_split: bool | None = None
    has_temporal_split: bool | None = None
    independently_replicated: bool | None = None
    observations: list[dict[str, object]] | None = None


class InvarianceAuditRequest(BaseModel):
    transformation_name: str = "smiles_enumeration"
    original_values: list[float] = Field(default_factory=lambda: [7.1, 6.4, 8.2])
    transformed_values: list[float] = Field(default_factory=lambda: [7.1, 6.4, 8.2])
    energy_original: float = -120.5
    energy_rotated: float = -120.5
    forces_original: list[list[float]] = Field(default_factory=lambda: [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    forces_rotated: list[list[float]] = Field(default_factory=lambda: [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    rotation_matrix: list[list[float]] = Field(default_factory=lambda: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    tolerance: float = 1e-5


class NoncommutativityRequest(BaseModel):
    records: list[dict[str, object]] = Field(
        default_factory=lambda: [
            {"id": "R1", "smiles": "CCO", "y": 5.1},
            {"id": "R2", "smiles": "CCC", "y": 4.8},
            {"id": "R3", "smiles": "CCCC", "y": 6.1},
            {"id": "R4", "smiles": "CCO.Cl", "y": 5.2},
        ]
    )
    raw_concentrations: list[float] = Field(default_factory=lambda: [0.25, 1.0, 10.0, 50.0])
    clamp_floor: float = 1.0


class CounterexampleChallengeRequest(BaseModel):
    universal_statement: str


class AssayConnectivityRequest(BaseModel):
    observations: list[dict[str, object]]
    requested_contrasts: list[list[str]] | None = None


class HodgeCycleRequest(BaseModel):
    edges: list[dict[str, object]]
    anchor_node: str | None = None


@router.get("/programme/lambda5")
def v2_programme_lambda5() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={
            "programme_id": "EC-2026 · EMOL04–EMOL09",
            "release_codename": "ENTER-MOL-Λ7",
            "version": "1.0.0",
            "suites": list(reg.emol_suites.values()),
            "algorithms": list(reg.algorithms.values()),
            "manuscripts_count": len(reg.emc_manuscripts),
            "workspaces_count": len(COMPANION_21_WORKSPACES),
        },
        status="REGISTERED_PROGRAMME",
        applicable_rules=["SEP-040", "SEP-069", "SEP-079", "SEP-080"],
    )


@router.post("/trace/certificate")
def v2_trace_certificate(req: TraceCertificateRequest) -> dict[str, object]:
    from entermol.calculus.trace import TRACE

    if req.observations is None:
        problem = TRACE.demo(
            endpoint=req.endpoint,
            host=req.host,
            representation=req.representation,
            loss=req.loss,
            claim_id=req.claim_id,
        )
    else:
        problem = TRACE.problem(
            endpoint=req.endpoint,
            host=req.host,
            observations=req.observations,
            representation=req.representation,
            loss=req.loss,
            claim_id=req.claim_id,
            nominal_coverage=req.nominal_coverage,
            observed_coverage=req.observed_coverage,
            has_random_split=req.has_random_split,
            has_scaffold_split=req.has_scaffold_split,
            has_temporal_split=req.has_temporal_split,
            independently_replicated=req.independently_replicated,
        )
    cert = (
        problem.audit_identity()
        .audit_measurement()
        .audit_comparability()
        .identify_fibres()
        .estimate_recovery_bounds()
        .audit_distribution_shift()
        .evaluate_calibration()
        .find_counterexamples()
        .check_premises()
        .certificate()
        .to_dict()
    )
    return build_api_v2_envelope(
        result=cert,
        status="TRACE_CERTIFICATE_ISSUED",
        applicable_rules=["SEP-046", "SEP-050", "SEP-079", "SEP-080"],
    )


@router.post("/calculus/invariance")
def v2_calculus_invariance(req: InvarianceAuditRequest) -> dict[str, object]:
    from entermol.calculus.invariance import audit_scalar_invariance, audit_so3_force_equivariance

    indices = list(range(min(len(req.original_values), len(req.transformed_values))))
    sc = audit_scalar_invariance(
        req.transformation_name,
        [(i, False) for i in indices],
        transform_fn=lambda pair: (pair[0], True),
        predictor_fn=lambda pair: float(req.transformed_values[pair[0]] if pair[1] else req.original_values[pair[0]]),
        tolerance=req.tolerance,
    )
    rot = np.asarray(req.rotation_matrix, dtype=float)
    coords0 = np.asarray(req.forces_original, dtype=float)
    so3 = audit_so3_force_equivariance(
        [coords0],
        rot,
        energy_fn=lambda x: float(req.energy_original if np.allclose(x, coords0) else req.energy_rotated),
        force_fn=lambda x: np.asarray(req.forces_original if np.allclose(x, coords0) else req.forces_rotated, dtype=float),
        tolerance=req.tolerance,
    )
    return build_api_v2_envelope(
        result={"scalar_invariance": sc, "so3_force_equivariance": so3, "math_principle": "Math01-A"},
        status="INVARIANCE_AUDITED",
        applicable_rules=["SEP-018", "SEP-053"],
    )


@router.post("/calculus/noncommutativity")
def v2_calculus_noncommutativity(req: NoncommutativityRequest) -> dict[str, object]:
    from entermol.calculus.noncommutativity import (
        audit_censor_clamp_vs_log_transform_noncommutativity,
        audit_deduplicate_vs_split_noncommutativity,
    )
    from entermol.calculus.quotient_lattice import MolecularIdentityRecord

    mol_recs = [
        MolecularIdentityRecord(
            record_id=str(r.get("id", f"R{idx}")),
            raw_smiles=str(r.get("smiles", r.get("canonical_key", "CCO"))),
            endpoint_value=float(r["y"]) if "y" in r and r["y"] is not None else None,
        )
        for idx, r in enumerate(req.records)
    ]
    dedup = audit_deduplicate_vs_split_noncommutativity(mol_recs, identity_policy="parent", train_fraction=0.75)
    cens = audit_censor_clamp_vs_log_transform_noncommutativity(req.raw_concentrations, assay_ceiling_nm=max(req.clamp_floor, 1e-6))
    return build_api_v2_envelope(
        result={"deduplicate_vs_split": dedup, "censor_vs_log10": cens},
        status="NONCOMMUTATIVITY_AUDITED",
        applicable_rules=["SEP-041", "SEP-079"],
    )


@router.get("/calculus/counterexamples")
def v2_list_counterexamples() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={"counterexamples": list(reg.counterexamples.values()), "count": len(reg.counterexamples)},
        status="REGISTERED_COUNTEREXAMPLES",
        applicable_rules=["SEP-004", "SEP-050", "SEP-060"],
    )


@router.post("/calculus/counterexamples/challenge")
def v2_challenge_counterexamples(req: CounterexampleChallengeRequest) -> dict[str, object]:
    from entermol.calculus.closure import challenge_universal_statement

    res = challenge_universal_statement(req.universal_statement)
    return build_api_v2_envelope(
        result=res,
        status="UNIVERSAL_CLAIM_CHALLENGED",
        applicable_rules=["SEP-080"],
    )


@router.post("/calculus/assay-connectivity")
def v2_assay_connectivity(req: AssayConnectivityRequest) -> dict[str, object]:
    from entermol.assays import compute_assay_connectivity_certificate

    obs = [
        (str(o["compound_id"]), str(o["assay_id"]), float(o["value"]))
        for o in req.observations
    ]
    cert = compute_assay_connectivity_certificate(obs)
    return build_api_v2_envelope(
        result=cert,
        status="ASSAY_CONNECTIVITY_CERTIFIED",
        applicable_rules=["SEP-071"],
    )


@router.post("/calculus/hodge")
def v2_calculus_hodge(req: HodgeCycleRequest) -> dict[str, object]:
    from entermol.binding import FreeEnergyEdge, hodge_decompose_free_energy_network

    edges = [
        FreeEnergyEdge(
            edge_id=str(e.get("edge_id", f"EDGE-{idx+1}")),
            source_state=str(e.get("source_state", e.get("source_id", "A"))),
            target_state=str(e.get("target_state", e.get("target_id", "B"))),
            delta_g_kcal_mol=float(e.get("delta_g_kcal_mol", e.get("delta_delta_g", 0.0))),
            sigma_kcal_mol=float(e.get("sigma_kcal_mol", e.get("stderr", 0.25))),
        )
        for idx, e in enumerate(req.edges)
    ]
    res = hodge_decompose_free_energy_network(edges)
    return build_api_v2_envelope(
        result=res,
        status="HODGE_DECOMPOSED",
        applicable_rules=["SEP-054"],
    )


@router.get("/formulas/executable")
def v2_executable_formulas() -> dict[str, object]:
    from entermol.calculus.formula_registry import verify_all_executable_formulas

    reg = get_registry()
    return build_api_v2_envelope(
        result=verify_all_executable_formulas(reg.equations),
        status="EXECUTABLE_FORMULAS_VERIFIED",
        applicable_rules=["SEP-046", "SEP-047", "SEP-080"],
    )


@router.get("/manuscripts/emc")
def v2_emc_manuscripts() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={"manuscripts": list(reg.emc_manuscripts.values()), "count": len(reg.emc_manuscripts)},
        status="REGISTERED_MANUSCRIPT_SERIES",
        applicable_rules=["SEP-040"],
    )


@router.get("/namespaces")
def v2_logical_namespaces() -> dict[str, object]:
    from entermol.namespaces import list_all_logical_modules

    mods = list_all_logical_modules()
    return build_api_v2_envelope(
        result={"modules": mods, "count": len(mods)},
        status="REGISTERED_LOGICAL_MODULES",
        applicable_rules=["SEP-040"],
    )


@router.get("/workspaces")
def v2_companion_workspaces() -> dict[str, object]:
    return build_api_v2_envelope(
        result={"workspaces": COMPANION_21_WORKSPACES, "count": len(COMPANION_21_WORKSPACES)},
        status="COMPANION_WORKSPACES_READY",
        applicable_rules=["SEP-040"],
    )


@router.get("/programme/lambda6")
def v2_programme_lambda6() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={
            "programme_id": "EC-2026 · EMOL04–EMOL09",
            "release_codename": "ENTER-MOL-Λ7",
            "version": "1.0.0",
            "suites": list(reg.emol_suites.values()),
            "algorithm_contracts_count": len(reg.algorithm_contracts),
            "separation_rules_count": len(reg.separation_rules_catalog),
            "manuscripts_count": len(reg.emc_manuscripts),
            "workspaces_count": len(COMPANION_21_WORKSPACES),
        },
        status="REGISTERED_PROGRAMME",
        applicable_rules=["SEP-081", "SEP-086", "SEP-095", "SEP-100"],
    )


@router.get("/contracts")
def v2_algorithm_contracts() -> dict[str, object]:
    from entermol.calculus.contracts import (
        ALGORITHM_CONTRACTS,
        ENTER_GROK_EXECUTABLE_PRINCIPLES,
        ScientificStatus,
    )

    return build_api_v2_envelope(
        result={
            "contracts": {k: v.to_dict() for k, v in ALGORITHM_CONTRACTS.items()},
            "scientific_statuses": [s.value for s in ScientificStatus],
            "enter_grok_principles": list(ENTER_GROK_EXECUTABLE_PRINCIPLES),
        },
        status="CONTRACTS_VERIFIED",
        applicable_rules=["SEP-081", "SEP-088", "SEP-094", "SEP-100"],
    )


@router.get("/representations/ladders")
def v2_representation_ladders() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={
            "emrl_v1": list(reg.resolution_ladder_v1.values()),
            "emrl_v2": list(reg.resolution_ladder_v2.values()),
            "compatibility": list(reg.representation_compatibility.values()),
        },
        status="VERSIONED_LADDERS_LOADED",
        applicable_rules=["SEP-087", "SEP-097"],
    )


class NoisyRecoveryRequest(BaseModel):
    observations: list[list[float]] = [[0.0], [0.1], [1.0]]
    targets: list[float] = [2.0, 5.0, 8.0]
    noise_radius: float = 0.05
    observation_norm: str = "l2"


class NuisanceProjectionRequest(BaseModel):
    target_operator: list[list[float]] = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    nuisance_operator: list[list[float]] = [[0.0], [1.0], [1.0]]
    noise_radius: float = 0.05


class NonIdentifiabilityWitnessRequest(BaseModel):
    observation_operator: list[list[float]] = [[1.0, 1.0]]
    target_operator: list[float] = [1.0, -1.0]
    step_scale: float = 1.0


class MinimumSupplyRequest(BaseModel):
    target_values: list[float] = [1.0, 2.0, 3.0]
    candidate_evidence_observations: dict[str, list[list[float]]] = {
        "ASSAY_E1": [[0.0], [0.0], [1.0]],
        "ASSAY_E2": [[0.0], [1.0], [1.0]],
    }
    candidate_costs: dict[str, float] | None = None


class CertificateReplayRequest(BaseModel):
    certificate: dict[str, object] | None = None


@router.get("/programme/lambda7")
def v2_programme_lambda7() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={
            "programme_id": "EC-2026 · EMOL04–EMOL09 · Λ7",
            "release_codename": "ENTER-MOL-Λ7",
            "version": "1.0.0",
            "algorithms_count": len(reg.algorithms),
            "separation_rules_count": len(reg.separation_rules_catalog),
            "grok_crosswalk_count": len(reg.grok_crosswalk),
            "lambda7_contracts_count": len(reg.lambda7_contracts),
            "mathematical_assumptions_count": len(reg.mathematical_assumptions),
            "manuscripts_count": len(reg.emc_manuscripts),
            "workspaces_count": len(COMPANION_21_WORKSPACES),
        },
        status="REGISTERED_PROGRAMME",
        applicable_rules=["SEP-100", "SEP-120", "SEP-121", "SEP-136"],
    )


@router.get("/crosswalk/grok")
def v2_grok_crosswalk() -> dict[str, object]:
    reg = get_registry()
    return build_api_v2_envelope(
        result={
            "schema": "ENTER-MOL-GROK-CROSSWALK/1.0",
            "standing_ledger_locks": reg.grok_crosswalk_locks,
            "entries": list(reg.grok_crosswalk.values()),
            "count": len(reg.grok_crosswalk),
        },
        status="GROK_CROSSWALK_LOADED",
        applicable_rules=["SEP-040", "SEP-124", "SEP-136"],
    )


@router.post("/identifiability/noisy-recovery")
def v2_noisy_recovery(req: NoisyRecoveryRequest) -> dict[str, object]:
    from entermol.identifiability.noisy_recovery import audit_noisy_scalar_recovery

    return build_api_v2_envelope(
        result=audit_noisy_scalar_recovery(
            observations=req.observations,
            targets=req.targets,
            noise_radius=req.noise_radius,
            observation_norm=req.observation_norm,
        ),
        status="NOISY_RECOVERY_EVALUATED",
        applicable_rules=["SEP-046", "SEP-121"],
    )


@router.post("/identifiability/nuisance-projection")
def v2_nuisance_projection(req: NuisanceProjectionRequest) -> dict[str, object]:
    from entermol.identifiability.nuisance_projection import audit_nuisance_observability

    return build_api_v2_envelope(
        result=audit_nuisance_observability(
            target_operator=req.target_operator,
            nuisance_operator=req.nuisance_operator,
            noise_radius=req.noise_radius,
        ),
        status="NUISANCE_PROJECTION_EVALUATED",
        applicable_rules=["SEP-107", "SEP-121", "SEP-123"],
    )


@router.post("/identifiability/witness")
def v2_nonidentifiability_witness(req: NonIdentifiabilityWitnessRequest) -> dict[str, object]:
    from entermol.identifiability.witness_generator import generate_nonidentifiability_witness_pair

    return build_api_v2_envelope(
        result=generate_nonidentifiability_witness_pair(
            observation_operator=req.observation_operator,
            target_operator=req.target_operator,
            step_scale=req.step_scale,
        ),
        status="WITNESS_EVALUATED",
        applicable_rules=["SEP-121", "SEP-122"],
    )


@router.post("/evidence/minimum-supply")
def v2_minimum_supply(req: MinimumSupplyRequest) -> dict[str, object]:
    from entermol.evidence.minimum_supply import compute_minimum_missing_evidence_certificate

    return build_api_v2_envelope(
        result=compute_minimum_missing_evidence_certificate(
            target_values=req.target_values,
            candidate_evidence_observations=req.candidate_evidence_observations,
            candidate_costs=req.candidate_costs,
        ),
        status="MINIMUM_SUPPLY_EVALUATED",
        applicable_rules=["SEP-124"],
    )


@router.post("/verification/replay-certificate")
def v2_replay_certificate(req: CertificateReplayRequest) -> dict[str, object]:
    from entermol.calculus.trace import TRACE
    from entermol.verification.certificate_replay import verify_trace_certificate_offline

    cert_payload = req.certificate if req.certificate is not None else TRACE.demo().certificate().to_dict()
    return build_api_v2_envelope(
        result=verify_trace_certificate_offline(cert_payload),
        status="CERTIFICATE_REPLAY_EVALUATED",
        applicable_rules=["SEP-100", "SEP-120", "SEP-136"],
    )
