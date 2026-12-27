from __future__ import annotations

import numpy as np
import pytest

from entermol.benchmarks import ObservationalFibreAuditor
from entermol.chemistry import circular_fingerprint
from entermol.core import (
    BarSegmentState,
    EpistemicInvariantError,
    OpenProblemRecord,
    ProblemBar,
)
from entermol.evidence import PremiseClosureEngine, ProblemBarLedger, evaluate_pilot_formula
from entermol.literature import EvidenceScopeFilter, HardFilterEvidenceRetriever
from entermol.registry import ScientificRegistry


def test_hard_filter_manuscript_scope_zero_leakage() -> None:
    reg = ScientificRegistry.load()
    retriever = HardFilterEvidenceRetriever(list(reg.papers.values()))

    # Query explicitly mentions Boltz-2 (PAPER-0002, a preprint), but hard filter restricts to PAPER-0008 (MACE-OFF)
    restricted_scope = EvidenceScopeFilter(selected_paper_ids=frozenset({"PAPER-0008"}))
    hits = retriever.retrieve("Boltz-2 log10 IC50 binding affinity FEP speed", scope=restricted_scope)
    assert all(h.paper.id == "PAPER-0008" for h in hits)

    # Excluding preprints hard-filters PAPER-0002 out completely
    no_preprint_scope = EvidenceScopeFilter(include_preprints=False)
    hits_np = retriever.retrieve("Boltz-2 dual affinity head", scope=no_preprint_scope)
    assert all(h.paper.publication_type != "preprint" for h in hits_np)
    assert "PAPER-0002" not in {h.paper.id for h in hits_np}


def test_typed_connection_algebra_blocks_non_prerequisite_and_emergence_edges() -> None:
    reg = ScientificRegistry.load()
    engine = PremiseClosureEngine(reg.connections, list(reg.hypotheses.values()))

    # PAPER-0012 declares PAPER-0011 (PoseBusters) as a DECLARED_PREREQUISITE,
    # whereas MODEL-BOLTZ-2 (SEPARATION) and HYP-0001 (EMERGENCE_PROPOSAL) also touch PAPER-0012.
    admissible = engine.admissible_premises("PAPER-0012")
    assert admissible == ["PAPER-0011"]
    assert "HYP-0001" not in admissible
    assert "MODEL-BOLTZ-2" not in admissible

    # PAPER-0003 has only a SOURCE_DEPENDENCY edge from PAPER-0001 -> formal premise set is empty
    assert engine.admissible_premises("PAPER-0003") == []
    assert len(engine.emergence_proposals()) >= 1


def test_observational_fibre_identifiability_catches_stereoisomer_cliff() -> None:
    smiles = ["C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1", "CCc1ccccc1"]
    p_ki = [8.5, 5.0, 4.8]  # 3.5 log-unit chiral activity cliff!

    # Chirality-blind 2D Morgan fingerprint collapses (R) and (S) onto the exact same fibre
    fps_blind = np.vstack([circular_fingerprint(s, include_chirality=False) for s in smiles])
    rep_blind = ObservationalFibreAuditor().audit(["R", "S", "Et"], fps_blind, p_ki, tolerance=0.5)
    assert rep_blind.colliding_fibre_count == 1
    assert rep_blind.identifiable_within_tolerance is False
    assert rep_blind.max_exact_fibre_spread == 3.5
    assert rep_blind.worst_collision_pair == ("R", "S")

    # Chirality-aware observation resolves the fibres -> exact fibre spread becomes 0.0
    fps_chiral = np.vstack([circular_fingerprint(s, include_chirality=True) for s in smiles])
    rep_chiral = ObservationalFibreAuditor().audit(["R", "S", "Et"], fps_chiral, p_ki, tolerance=0.5)
    assert rep_chiral.colliding_fibre_count == 0
    assert rep_chiral.identifiable_within_tolerance is True
    assert rep_chiral.max_exact_fibre_spread == 0.0


def test_problem_bar_ledger_muted_non_counting_and_terminal_empty_lock() -> None:
    reg = ScientificRegistry.load()
    rows = ProblemBarLedger(list(reg.problems.values())).summary()
    assert len(rows) == 16
    assert all(r["terminal_bar_empty"] is True for r in rows)

    # Attempting to close the terminal bar of an unsolved standing problem raises EpistemicInvariantError
    with pytest.raises(EpistemicInvariantError):
        OpenProblemRecord(
            id="PROBLEM-999",
            title="Illegal closed bar on unsolved problem",
            question="Test?",
            domain="test",
            is_solved=False,
            bars=[ProblemBar(label="Bar 1", segments=[BarSegmentState.FILLED, BarSegmentState.FILLED])],
        )


def test_conjecture_pilot_recalculates_without_promotion() -> None:
    reg = ScientificRegistry.load()
    hyp = reg.hypotheses["HYP-0001"]
    base = evaluate_pilot_formula(hyp)
    perturbed = evaluate_pilot_formula(hyp, {"p_clash": 0.60, "t_ns": 50.0})
    assert perturbed["calculated_value"] < base["calculated_value"]
    assert perturbed["promoted"] is False
    assert perturbed["premise_eligible"] is False
    assert perturbed["bar_increment"] == 0
