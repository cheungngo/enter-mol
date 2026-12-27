"""Eight Metamorphic Scientific Invariant Tests (Section 28.3)."""
from __future__ import annotations

import math

from entermol.atomistic import compute_relative_energy_errors
from entermol.core import HostEvaluationSpec, HostObservationSpec, HostProvenanceSpec, ScientificHost, ScientificHostCompatibilityEngine
from entermol.evidence import PremiseClosureEngine, ProblemBarLedger, evaluate_pilot_formula
from entermol.identifiability import FibreRecord, audit_exact_fibres_detailed
from entermol.literature import EvidenceScopeFilter, HardFilterEvidenceRetriever
from entermol.registry import ScientificRegistry


def test_all_eight_metamorphic_scientific_invariants() -> None:
    reg = ScientificRegistry.load()

    # 1. Reorder equivalent records -> Aggregate metric unchanged
    recs_a = [
        FibreRecord("A", "OBS-1", 8.2, unit="pKi", host_id="H1"),
        FibreRecord("B", "OBS-1", 5.2, unit="pKi", host_id="H1"),
        FibreRecord("C", "OBS-2", 6.1, unit="pKi", host_id="H1"),
    ]
    recs_b = list(reversed(recs_a))
    assert math.isclose(
        audit_exact_fibres_detailed(recs_a).value.max_diameter,
        audit_exact_fibres_detailed(recs_b).value.max_diameter,
    )

    # 2. Add constant energy offset -> Compatible relative-energy errors unchanged
    e1 = compute_relative_energy_errors([-10.0, -8.5, -6.2], [-10.0, -8.0, -6.5])
    e2 = compute_relative_energy_errors([490.0, 491.5, 493.8], [-910.0, -908.0, -906.5])
    assert math.isclose(e1["mae_delta_e"].unwrap(), e2["mae_delta_e"].unwrap(), abs_tol=1e-9)  # type: ignore[union-attr]

    # 3. Duplicate a source reference -> Independent evidence count unchanged
    edges_single = list(reg.connections)
    edges_dup = edges_single + [edges_single[1].model_copy(update={"edge_id": "EDGE-DUP"})]
    assert PremiseClosureEngine(edges_single).admissible_premises("PAPER-0012") == PremiseClosureEngine(edges_dup).admissible_premises("PAPER-0012")

    # 4. Remove measurement -> Missingness increases, not zero count
    recs_removed = [recs_a[0], recs_a[1], FibreRecord("C", "OBS-2", None, unit="pKi", host_id="H1")]
    aud_full = audit_exact_fibres_detailed(recs_a).value
    aud_rem = audit_exact_fibres_detailed(recs_removed).value
    assert aud_rem.excluded_missing_records == aud_full.excluded_missing_records + 1

    # 5. Add out-of-scope passage -> Grounded answer scope unchanged
    preprint_paper = reg.papers["PAPER-0002"]
    peer_papers = [p for p in reg.papers.values() if p.publication_type == "peer_reviewed"]
    scope_peer = EvidenceScopeFilter(include_preprints=False, exclude_preprints=True)
    hits_without = HardFilterEvidenceRetriever(peer_papers).retrieve("Boltz-2 dual affinity", scope=scope_peer)
    hits_with = HardFilterEvidenceRetriever(peer_papers + [preprint_paper]).retrieve("Boltz-2 dual affinity", scope=scope_peer)
    assert [h.passage.passage_id for h in hits_without] == [h.passage.passage_id for h in hits_with]

    # 6. Rename display label -> Scientific record identity unchanged
    m_orig = reg.models["MODEL-UMA-S-1P2P1"]
    m_renamed = m_orig.model_copy(update={"name": "UMA Renamed Display Label"})
    assert m_orig.id == m_renamed.id

    # 7. Recalculate conjecture -> Scientific verification & open problem bars unchanged
    before_bars = ProblemBarLedger(list(reg.problems.values())).summary()
    pilot_out = evaluate_pilot_formula(reg.hypotheses["HYP-0007"], {"n_records": 25.0, "assumed_correlation_rho": 0.8})
    after_bars = ProblemBarLedger(list(reg.problems.values())).summary()
    assert pilot_out["promoted"] is False
    assert pilot_out["bar_increment"] == 0
    assert before_bars == after_bars

    # 8. Replace a metric revision -> Comparison requires fresh compatibility check (blocked if mismatched)
    host_v1 = ScientificHost(
        host_id="H-M1",
        entity_type="benchmark",
        observation=HostObservationSpec(endpoint="rmsd", unit="A"),
        evaluation=HostEvaluationSpec(dataset_version="1.0", split_id="s1", metric_version="metric-v1"),
        provenance=HostProvenanceSpec(source_id="PAPER-0011"),
    )
    host_v2 = host_v1.model_copy(
        update={
            "id": "H-M2",
            "evaluation": host_v1.evaluation.model_copy(update={"metric_version": "metric-v2"}),
        }
    )
    assert ScientificHostCompatibilityEngine().compare(host_v1, host_v2).value.directly_comparable is False
