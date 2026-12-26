from __future__ import annotations

from pathlib import Path

from entermol.cli.main import main

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_mvp_acceptance_workflow(capsys, tmp_path: Path) -> None:
    assert main(["verify-ledger"]) == 0
    out_ledger = capsys.readouterr().out
    assert '"ast_epistemic_traps": 0' in out_ledger

    assert (
        main(
            [
                "ask",
                "What changed between 2025 and 2026 across co-folding, affinity estimation, generative chemistry, ML force fields, and therapeutic foundation models?",
                "--mode",
                "grounded",
            ]
        )
        == 0
    )
    out_ask = capsys.readouterr().out
    assert "GROUNDED" in out_ask

    report_path = tmp_path / "observatory_2025_2026.md"
    assert main(["report", "--period", "2025-2026", "--output", str(report_path)]) == 0
    report_md = report_path.read_text(encoding="utf-8")
    for required_section in (
        "MODEL-BOLTZ-2",
        "MODEL-OPENFOLD3",
        "MODEL-RFDIFFUSION3",
        "MODEL-AIMNET2-MACRO",
        "MODEL-TXGEMMA-27B",
        "Contradiction",
        "PROBLEM-001",
        "SEP-009",
    ):
        assert required_section in report_md

    assert (
        main(
            [
                "structure-compare",
                str(REPO_ROOT / "benchmarks/fixtures/tyk2_complex_clashing_pred.pdb"),
                str(REPO_ROOT / "benchmarks/fixtures/tyk2_complex_ref.pdb"),
            ]
        )
        == 0
    )
    out_struct = capsys.readouterr().out
    assert '"pose_valid": false' in out_struct
