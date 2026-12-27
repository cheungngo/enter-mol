from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient

from entermol.api.main import app

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_fastapi_v2_scientific_envelopes_and_six_companion_modes() -> None:
    client = TestClient(app)

    for path in (
        "/api/v2/models",
        "/api/v2/models/uma-s-1.2.1",
        "/api/v2/models/MODEL-BOLTZGEN/lineage",
        "/api/v2/models/MODEL-UMA-S-1P2P1/licenses",
        "/api/v2/claims",
        "/api/v2/claims/CLAIM-0101",
        "/api/v2/claims/CLAIM-0101/premises",
        "/api/v2/claims/CLAIM-0101/limitations",
        "/api/v2/hosts/HOST-0001",
        "/api/v2/ensembles/ENS-0001",
        "/api/v2/ensembles/ENS-0001/semantics",
        "/api/v2/atomistic/reports/ATOM-REP-UMA-001",
        "/api/v2/cellular/datasets",
        "/api/v2/cellular/reports/BENCH-CELL-001",
        "/api/v2/benchmarks/BENCH-RUN-COFOLD-2026",
        "/api/v2/benchmarks/BENCH-RUN-COFOLD-2026/leakage",
        "/api/v2/benchmarks/BENCH-RUN-COFOLD-2026/cohorts",
        "/api/v2/fibres/SYNTH-001",
        "/api/v2/fibres/SYNTH-001/witnesses",
        "/api/v2/fibres/SYNTH-001/modulus",
        "/api/v2/bridges/BRIDGE-0001",
        "/api/v2/bridges/BRIDGE-0001/requirements",
        "/api/v2/problems",
        "/api/v2/problems/PROBLEM-012",
        "/api/v2/conjectures/HYP-0007",
        "/api/v2/credibility/COU-0001",
        "/api/v2/observatory/2025-2026",
    ):
        res = client.get(path)
        assert res.status_code == 200, f"Failed GET {path}: {res.text}"
        env = res.json()
        assert env["schema_version"] == "2.0"
        assert "applicable_rules" in env
        assert env["provenance"]["bar_increment"] == 0

    host_cmp = client.post("/api/v2/hosts/compare", json={"left_host_id": "HOST-0001", "right_host_id": "HOST-0002"})
    assert host_cmp.status_code == 200
    assert host_cmp.json()["status"] == "INCOMPATIBLE_HOST"

    uma = json.loads((REPO_ROOT / "benchmarks/retrospective/uma.json").read_text(encoding="utf-8"))
    mace = json.loads((REPO_ROOT / "benchmarks/retrospective/mace.json").read_text(encoding="utf-8"))
    atom_cmp = client.post("/api/v2/atomistic/compare-reports", json={"left_report": uma, "right_report": mace})
    assert atom_cmp.status_code == 200
    assert atom_cmp.json()["result"]["comparison_admitted"] is True

    for endpoint, q in (
        ("/api/v2/companion/ask", "Does BioEmu-2 establish experimentally calibrated equilibrium populations?"),
        ("/api/v2/companion/compare", "Is UMA more accurate than MACE?"),
        ("/api/v2/companion/review", "Does agreement between two predictive models establish experimental activity?"),
        ("/api/v2/companion/audit", "Audit UMA and BioEmu-2 licenses and reproducibility."),
    ):
        cres = client.post(endpoint, json={"question": q})
        assert cres.status_code == 200
        assert cres.json()["schema_version"] == "2.0"
        assert cres.json()["result"]["bar_increment"] == 0
