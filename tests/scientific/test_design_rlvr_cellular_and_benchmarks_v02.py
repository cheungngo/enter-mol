from __future__ import annotations

import math

from entermol.benchmarks import (
    BenchmarkRecordMeta,
    audit_training_manifest_leakage,
    build_common_temporal_cohort,
    effective_sample_size_shared_lineage,
    grouped_paired_bootstrap,
    kendall_ranking_instability,
    materialize_benchmark_views,
)
from entermol.chemistry import (
    ReasoningBenchmarkItem,
    decompose_reasoning_response,
    evaluate_verifiable_reasoning_benchmark,
)
from entermol.design import (
    REGISTERED_GENERATIVE_STUDIES,
    ReportedOutcomeRate,
    audit_generative_study,
    compare_reported_rates,
)
from entermol.evidence import PremiseClosureEngine
from entermol.perturbation import (
    REGISTERED_CELLULAR_BENCHMARKS,
    PerturbationBenchmarkFamily,
    check_modality_transfer_claim,
    comparable_cell_reports,
    export_cellular_evidence_envelope,
)
from entermol.registry import ScientificRegistry


def test_generative_denominator_incomparability_and_availability_splits() -> None:
    r_filtered = ReportedOutcomeRate("S1", k=6, n=10, denominator_kind="TOP_10_FILTERED", endpoint="nm_binding")
    r_raw = ReportedOutcomeRate("S2", k=6, n=100, denominator_kind="TOTAL_GENERATED", endpoint="nm_binding")
    r_missing = ReportedOutcomeRate("S3", k=6, n=None, denominator_kind="TOP_10_FILTERED", endpoint="nm_binding")
    assert compare_reported_rates(r_filtered, r_raw) == "INCOMPARABLE_DENOMINATORS"
    assert compare_reported_rates(r_filtered, r_missing) == "MISSING_DENOMINATOR"

    chai2_audit = audit_generative_study(REGISTERED_GENERATIVE_STUDIES["DESIGN-STUDY-CHAI2"])
    assert chai2_audit["open_weights_available"] is False


def test_rlvr_verifiable_answer_accounting_and_zero_denominator_lifted() -> None:
    empty_res = evaluate_verifiable_reasoning_benchmark([]).value
    assert empty_res["verified_accuracy"]["status"] == "MISSING"
    assert empty_res["verified_accuracy"]["zero_imputed"] is False

    items = [
        ReasoningBenchmarkItem("Q1", "formula_interpretation", "C6H6O", "c1ccccc1O", True, True, 2, 0),
        ReasoningBenchmarkItem("Q2", "formula_interpretation", "C6H6O", "INVALID_SMILES(((", True, False, 2, 1),
    ]
    res = evaluate_verifiable_reasoning_benchmark(items).value
    assert res["verified_accuracy"]["value"] == 0.5
    assert res["invalid_rate"]["value"] == 0.5
    assert res["unsupported_claim_rate"]["value"] == 0.25

    decomp = decompose_reasoning_response(
        "Q1",
        raw_trace="Long unverified chain of thought...",
        final_answer="c1ccccc1O",
        registered_fact_ids={"CLAIM-0001"},
        cited_fact_ids=["UNREGISTERED-99"],
    )
    assert decomp.narrative_treated_as_proof is False
    assert len(decomp.unsupported_assertions) >= 1


def test_cellular_metric_profile_separation_and_cross_repo_envelope() -> None:
    vcc25 = REGISTERED_CELLULAR_BENCHMARKS["BENCH-CELL-VCC-2025"]
    vcc26 = REGISTERED_CELLULAR_BENCHMARKS["BENCH-CELL-VCC-2026"]
    tahoe = REGISTERED_CELLULAR_BENCHMARKS["BENCH-CELL-001"]

    cmp_25_26 = comparable_cell_reports(vcc25, vcc26)
    assert cmp_25_26["status"] == "NOT_DIRECTLY_COMPARABLE"
    assert "metric_profile_id" in cmp_25_26["fields"]

    cmp_crispr_chem = comparable_cell_reports(vcc26, tahoe)
    assert cmp_crispr_chem["status"] == "NOT_DIRECTLY_COMPARABLE"
    assert "SEP-031" in cmp_crispr_chem["applicable_rules"]

    transfer = check_modality_transfer_claim(vcc26, PerturbationBenchmarkFamily.CHEMICAL_PERTURBATION)
    assert transfer["admitted"] is False
    assert transfer["rule"] == "SEP-031"

    env = export_cellular_evidence_envelope(tahoe)
    dumped = env.model_dump(by_alias=True)
    assert dumped["schema"] == "enter-evidence-envelope/v1"
    assert dumped["transfer"]["verification_transfer"] is False


def test_unknown_training_cutoff_not_clean_common_cohort_and_grouped_bootstrap() -> None:
    # SEP-034: Missing training manifest NEVER reports clean
    leak = audit_training_manifest_leakage(
        training_manifest_supplied=False,
        training_cutoff=None,
        record_release_dates=["2026-01-01"],
    )
    assert leak.overall_status == "LEAKAGE_STATUS_UNKNOWN"
    assert leak.exact_record_overlap == "UNKNOWN"

    records = [
        BenchmarkRecordMeta("R-2022", "2022-05-01", independently_reproduced=True),
        BenchmarkRecordMeta("R-2024", "2024-07-01", is_novel_scaffold=False, independently_reproduced=True),
        BenchmarkRecordMeta("R-2026", "2026-01-15", independently_reproduced=False),
    ]
    cutoffs = {"MODEL-BOLTZ-2": "2023-06-01", "MODEL-OPENFOLD3": "2025-06-01"}
    cohort = build_common_temporal_cohort(records, cutoffs)
    assert cohort["status"] == "COMMON_COHORT_ESTABLISHED"
    assert cohort["common_cutoff"] == "2025-06-01"
    assert cohort["common_comparison_cohort"] == ["R-2026"]
    assert cohort["model_specific_eligible_cohorts"]["MODEL-BOLTZ-2"] == ["R-2024", "R-2026"]

    # Unknown cutoff blocks common cohort
    blocked = build_common_temporal_cohort(records, {"MODEL-UMA": None, "MODEL-BOLTZ-2": "2023-06-01"})
    assert blocked["status"] == "COMMON_COHORT_BLOCKED_UNKNOWN_CUTOFF"

    views = materialize_benchmark_views(records, cutoffs)
    assert len(views) == 8
    assert views["VIEW-001"]["sample_size"] == 3
    assert views["VIEW-006"]["sample_size"] == 1

    # Grouped paired bootstrap reproducibility
    diffs = {"kinase_family": [0.12, 0.15, 0.14], "gpcr_family": [0.08, 0.10], "protease_family": [0.18, 0.20]}
    b1 = grouped_paired_bootstrap(diffs, repetitions=1000, seed=42)
    b2 = grouped_paired_bootstrap(diffs, repetitions=1000, seed=42)
    assert b1 == b2
    assert b1["lower"] > 0.0

    # Shared lineage non-independence & Section 22 HYP-0007 table check
    reg = ScientificRegistry.load()
    lineage = PremiseClosureEngine(reg.connections, list(reg.hypotheses.values()))
    assert lineage.are_independent_sources("MODEL-BOLTZ-2", "MODEL-BOLTZGEN") is False
    assert math.isclose(round(effective_sample_size_shared_lineage(10, 0.50), 2), 1.82)

    instab = kendall_ranking_instability(["M1", "M2", "M3"], ["M3", "M2", "M1"])
    assert instab["kendall_tau"] == -1.0
    assert instab["ranking_instability"] == 2.0
