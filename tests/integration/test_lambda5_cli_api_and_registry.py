"""End-to-end integration verification of EnterMol v0.8.0 (`ENTER-MOL-Λ5`):
- 18 registered `EMC01-A`..`EMC06-C` mathematical manuscripts
- 5 research suites `SUITE-EMOL04`..`SUITE-EMOL08`
- 11 JSON schemas including `enter-mol-trace-v1.json` & `invariance-audit-v1.json`
- All 9 new CLI subcommands (`trace`, `invariance audit`, `noncommutativity`, `counterexamples`,
  `assay-connectivity`, `hodge-cycle`, `formula-inspect`, `manuscripts`, `namespaces`)
- All 11 new FastAPI `/api/v2/*` endpoints and 21 Companion workspaces.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from entermol import PROGRAMME_ID, RELEASE_CODENAME, __version__
from entermol.api.main import app
from entermol.cli.main import main as cli_main
from entermol.registry.publications.loader import ScientificRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
client = TestClient(app)


def test_release_metadata_v080_lambda5() -> None:
    assert __version__ == "0.8.0"
    assert RELEASE_CODENAME == "ENTER-MOL-Λ5"
    assert "EMOL04" in PROGRAMME_ID and "EMOL08" in PROGRAMME_ID


@pytest.mark.parametrize(
    "ms_id",
    [
        "EMC01-A", "EMC01-B", "EMC01-C",
        "EMC02-A", "EMC02-B", "EMC02-C",
        "EMC03-A", "EMC03-B", "EMC03-C",
        "EMC04-A", "EMC04-B", "EMC04-C",
        "EMC05-A", "EMC05-B", "EMC05-C",
        "EMC06-A", "EMC06-B", "EMC06-C",
    ],
)
def test_all_18_emc_manuscripts_registered_and_bar_locked(ms_id: str) -> None:
    reg = ScientificRegistry.load()
    assert ms_id in reg.emc_manuscripts
    ms = reg.emc_manuscripts[ms_id]
    assert ms["bar_increment"] == 0
    assert len(str(ms["title"])) > 10
    assert str(ms["implementation_module"]).startswith("entermol.")


@pytest.mark.parametrize("suite_id", ["SUITE-EMOL04", "SUITE-EMOL05", "SUITE-EMOL06", "SUITE-EMOL07", "SUITE-EMOL08"])
def test_all_5_emol_research_suites_registered(suite_id: str) -> None:
    reg = ScientificRegistry.load()
    assert suite_id in reg.emol_suites
    assert reg.emol_suites[suite_id]["bar_increment"] == 0


@pytest.mark.parametrize("schema_file", ["enter-mol-trace-v1.json", "invariance-audit-v1.json"])
def test_lambda5_json_schemas_valid(schema_file: str) -> None:
    raw = json.loads((REPO_ROOT / "schemas" / schema_file).read_text(encoding="utf-8"))
    assert raw["$schema"].startswith("https://json-schema.org/draft/2020-12")
    assert "properties" in raw


@pytest.mark.parametrize(
    "cli_args",
    [
        ["verify-ledger", "--strict"],
        ["trace"],
        ["invariance", "audit", "--contract", "registry/invariance.yaml"],
        ["noncommutativity"],
        ["counterexamples"],
        ["assay-connectivity"],
        ["hodge-cycle"],
        ["formula-inspect"],
        ["formula-inspect", "--equation-id", "EMC-SIE-002"],
        ["manuscripts"],
        ["namespaces"],
    ],
)
def test_lambda5_cli_subcommands_exit_zero_and_emit_json(cli_args: list[str], capsys) -> None:
    rc = cli_main(cli_args)
    assert rc == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert isinstance(parsed, dict)


def test_lambda5_fastapi_v2_endpoints_and_21_workspaces() -> None:
    r_prog = client.get("/api/v2/programme/lambda5")
    assert r_prog.status_code == 200
    body = r_prog.json()
    assert body["provenance"]["bar_increment"] == 0
    assert body["result"]["release_codename"] == "ENTER-MOL-Λ5"
    assert body["result"]["manuscripts_count"] == 18
    assert body["result"]["workspaces_count"] == 21

    r_trace = client.post("/api/v2/trace/certificate", json={})
    assert r_trace.status_code == 200
    cert = r_trace.json()["result"]
    assert cert["schema"] == "enter-mol-trace/1.0"
    assert cert["verdict"]["bar_increment"] == 0
    assert cert["verdict"]["clinical_use"] == "BLOCKED"

    r_inv = client.post("/api/v2/calculus/invariance", json={})
    assert r_inv.status_code == 200
    assert r_inv.json()["result"]["math_principle"] == "Math01-A"

    r_nc = client.post("/api/v2/calculus/noncommutativity", json={})
    assert r_nc.status_code == 200
    assert r_nc.json()["result"]["deduplicate_vs_split"]["commutation_status"] == "NONCOMMUTING"

    r_ce = client.get("/api/v2/calculus/counterexamples")
    assert r_ce.status_code == 200
    assert r_ce.json()["result"]["count"] == 7

    r_chal = client.post(
        "/api/v2/calculus/counterexamples/challenge",
        json={"universal_statement": "Higher fingerprint similarity always implies similar activity"},
    )
    assert r_chal.status_code == 200
    assert len(r_chal.json()["result"]) >= 1

    r_ac = client.post(
        "/api/v2/calculus/assay-connectivity",
        json={
            "observations": [
                {"compound_id": "C1", "assay_id": "A1", "value": 7.1},
                {"compound_id": "C2", "assay_id": "A2", "value": 6.4},
            ]
        },
    )
    assert r_ac.status_code == 200
    assert r_ac.json()["result"]["globally_connected"] is False

    r_hdg = client.post(
        "/api/v2/calculus/hodge",
        json={
            "edges": [
                {"source_state": "A", "target_state": "B", "delta_g_kcal_mol": -1.0, "sigma_kcal_mol": 0.2},
                {"source_state": "B", "target_state": "C", "delta_g_kcal_mol": -1.2, "sigma_kcal_mol": 0.2},
                {"source_state": "C", "target_state": "A", "delta_g_kcal_mol": 2.5, "sigma_kcal_mol": 0.2},
            ]
        },
    )
    assert r_hdg.status_code == 200
    assert float(r_hdg.json()["result"]["weighted_orthogonality_error"]) < 1e-10

    r_fm = client.get("/api/v2/formulas/executable")
    assert r_fm.status_code == 200
    assert r_fm.json()["result"]["emc_executable_count"] == 14

    r_ms = client.get("/api/v2/manuscripts/emc")
    assert r_ms.status_code == 200
    assert r_ms.json()["result"]["count"] == 18

    r_ns = client.get("/api/v2/namespaces")
    assert r_ns.status_code == 200
    assert r_ns.json()["result"]["count"] == 36

    r_ws = client.get("/api/v2/workspaces")
    assert r_ws.status_code == 200
    assert r_ws.json()["result"]["count"] == 21
