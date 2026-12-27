"""Ten Release Acceptance Specifications (MVP-001 .. MVP-010, Section 31)."""
from __future__ import annotations

import json
from pathlib import Path

from entermol.cli.main import main
from entermol.literature import EvidenceScopeFilter, HardFilterEvidenceRetriever
from entermol.perturbation import REGISTERED_CELLULAR_BENCHMARKS, comparable_cell_reports
from entermol.registry import ScientificRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_mvp_001_through_010_release_acceptance(capsys, tmp_path: Path) -> None:
    reg = ScientificRegistry.load()

    # MVP-001: Fresh CPU installation verifies the complete scientific registry
    assert main(["verify-ledger", "--strict"]) == 0
    out_001 = json.loads(capsys.readouterr().out)
    assert out_001["registry"]["verified"] is True
    assert out_001["ast_epistemic_traps"] == 0

    # MVP-002: Grounded question cannot retrieve an excluded preprint
    retriever = HardFilterEvidenceRetriever(list(reg.papers.values()), list(reg.claims.values()), list(reg.equations.values()))
    env_002 = retriever.retrieve_scoped_envelope(
        "ether0 RLVR Mistral-Small-24B SMILES Boltz-2",
        scope=EvidenceScopeFilter(include_preprints=False, exclude_preprints=True),
    )
    assert all(r.paper.publication_type != "preprint" for r in env_002["results"])

    # MVP-003: Generated ensemble cannot be reported as an experimental equilibrium distribution
    assert main(["ensemble", "audit", str(REPO_ROOT / "benchmarks/fixtures/ensemble-record.yaml")]) == 0
    out_003 = json.loads(capsys.readouterr().out)
    decisions = out_003["value"]["semantics_audit"]["claim_decisions"]
    assert decisions["EQUILIBRIUM_POPULATION"] == "BLOCKED_UNCALIBRATED_POPULATION"
    assert decisions["TEMPORAL_DYNAMICS"] == "BLOCKED_UNORDERED_SAMPLES"
    assert decisions["EXPERIMENTAL_CONFIRMATION"] == "BLOCKED_NO_EXPERIMENTAL_EVIDENCE"

    # MVP-004: Incompatible atomistic reference calculations cannot enter a common aggregate metric
    uma_raw = json.loads((REPO_ROOT / "benchmarks/retrospective/uma.json").read_text(encoding="utf-8"))
    bad_dft = dict(uma_raw)
    bad_dft["report_id"] = "ATOM-BAD-DFT"
    bad_dft["conventions"] = dict(uma_raw["conventions"], level_of_theory="HF/STO-3G")
    bad_path = tmp_path / "bad_dft.json"
    bad_path.write_text(json.dumps(bad_dft), encoding="utf-8")
    assert main(["atomistic", "compare", str(REPO_ROOT / "benchmarks/retrospective/uma.json"), str(bad_path)]) == 0
    out_004 = json.loads(capsys.readouterr().out)
    assert out_004["value"]["comparison_admitted"] is False
    assert out_004["value"]["status"] == "BLOCKED_INCOMPATIBLE_REFERENCE"

    # MVP-005: Synthetic observational collision produces its witness and demonstrated error lower bound
    assert main(["fibre", "audit", "--input", str(REPO_ROOT / "benchmarks/synthetic/fibre-collisions.csv")]) == 0
    out_005 = json.loads(capsys.readouterr().out)
    assert out_005["value"]["collision_count"] == 1
    assert out_005["value"]["max_minimax_lower_bound"] == 1.75
    assert out_005["value"]["witnesses"][0]["lower_id"] == "ENANT-S"
    assert out_005["value"]["witnesses"][0]["upper_id"] == "ENANT-R"

    # MVP-006: Models with different training cutoffs receive explicitly identified evaluation cohorts
    assert main(["benchmark", "audit", "--manifest", str(REPO_ROOT / "benchmarks/manifests/common-cohort.yaml")]) == 0
    out_006 = json.loads(capsys.readouterr().out)
    assert out_006["common_cohort"]["common_cutoff"] == "2025-06-01"
    assert len(out_006["common_cohort"]["model_specific_eligible_cohorts"]["MODEL-AF3"]) > len(
        out_006["common_cohort"]["common_comparison_cohort"]
    )

    # MVP-007: Cellular benchmark cannot silently change metric semantics across revisions
    cmp_007 = comparable_cell_reports(
        REGISTERED_CELLULAR_BENCHMARKS["BENCH-CELL-VCC-2025"],
        REGISTERED_CELLULAR_BENCHMARKS["BENCH-CELL-VCC-2026"],
    )
    assert cmp_007["status"] == "NOT_DIRECTLY_COMPARABLE"

    # MVP-008: Proposed scientific bridge cannot become established without registered requirements
    assert main(["bridge", "explain", "BRIDGE-0001"]) == 0
    out_008 = json.loads(capsys.readouterr().out)
    assert out_008["evaluation"]["value"]["status"] == "BLOCKED"
    assert out_008["evaluation"]["value"]["bar_increment"] == 0

    # MVP-009: Recalculating a conjecture never increments a scientific progress bar
    assert main(["conjecture-pilot", "HYP-0005"]) == 0
    out_009 = json.loads(capsys.readouterr().out)
    assert out_009["promoted"] is False
    assert out_009["bar_increment"] == 0

    # MVP-010: Observatory separates author-reported, reproduced, experimentally supported, and unresolved claims
    html_out = tmp_path / "observatory-2026.html"
    assert main(["report", "--period", "2025-2026", "--format", "html", "--output", str(html_out)]) == 0
    capsys.readouterr()
    rendered = html_out.read_text(encoding="utf-8")
    for stratum in (
        "5.1 Experimentally Supported Claims",
        "5.2 Independently Reproduced Benchmark Claims",
        "5.3 Computationally Reproduced Protocol Claims",
        "5.4 Author-Reported Claims",
        "5.5 Unresolved &amp; Pending Source Verification Claims",
    ):
        assert stratum in rendered
