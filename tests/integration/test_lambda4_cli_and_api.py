from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from entermol.api.main import app
from entermol.cli.main import ALL_12_MODES, main
from entermol.registry.publications.loader import ScientificRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
client = TestClient(app)


@pytest.mark.parametrize("mode", ALL_12_MODES)
def test_cli_ask_supports_all_12_companion_modes(mode: str, capsys) -> None:
    rc = main(["ask", "Does EMOL03 establish reliable scaffold-shift toxicity calibration?", "--mode", mode])
    assert rc == 0
    out = capsys.readouterr().out
    assert len(out.strip()) > 60
    if mode == "calibrate":
        assert "NOT ESTABLISHED" in out
        assert "0.1646" in out
        assert "EMOL03vQ" in out


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/v2/companion/ask",
        "/api/v2/companion/develop",
        "/api/v2/companion/plain",
        "/api/v2/companion/compare",
        "/api/v2/companion/review",
        "/api/v2/companion/audit",
        "/api/v2/companion/identify",
        "/api/v2/companion/challenge",
        "/api/v2/companion/calibrate",
        "/api/v2/companion/transport",
        "/api/v2/companion/reproduce",
        "/api/v2/companion/prioritize_evidence",
    ],
)
def test_fastapi_v2_all_12_companion_endpoints(endpoint: str) -> None:
    res = client.post(endpoint, json={"question": "Evaluate molecular scaffold shift calibration and BioEmu-2 ensembles."})
    assert res.status_code == 200
    body = res.json()
    assert body["schema_version"] == "2.0"
    assert body["provenance"]["bar_increment"] == 0
    assert body["result"]["bar_increment"] == 0


@pytest.mark.parametrize(
    "subcmd",
    [
        ["reconcile-emol03"],
        ["claim-challenge", "CLAIM-0101"],
        ["sie2-audit"],
        ["calibrate-audit"],
        ["pareto-audit"],
        ["transport-audit"],
        ["voi-rank"],
    ],
)
def test_cli_lambda4_scientific_subcommands(subcmd: list[str], capsys) -> None:
    assert main(subcmd) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)


@pytest.mark.parametrize("claim_id", ["CLAIM-0001", "CLAIM-0002", "CLAIM-0101", "CLAIM-0102", "CLAIM-0103"])
def test_fastapi_v2_claim_challenge_8_facets(claim_id: str) -> None:
    res = client.get(f"/api/v2/claims/{claim_id}/challenge")
    assert res.status_code == 200
    bundle = res.json()["result"]
    for facet in ("evidence", "assumptions", "counterevidence", "dependencies", "uncertainty", "missing", "reproduce", "challenge"):
        assert facet in bundle
    assert bundle["bar_increment"] == 0


def test_fastapi_v2_lambda4_algorithmic_endpoints() -> None:
    r_rec = client.get("/api/v2/reconciliation/emol03-r2")
    assert r_rec.status_code == 200
    assert r_rec.json()["result"]["reconciled_items_count"] == 18

    r_prog = client.get("/api/v2/programme/emol04")
    assert r_prog.status_code == 200
    assert len(r_prog.json()["result"]["studies"]) == 27
    assert len(r_prog.json()["result"]["algorithms"]) == 27

    r_sie = client.post("/api/v2/sie2/loss-bounds", json={"observations": [["K1", 8.5], ["K1", 5.0], ["K2", 4.8]]})
    assert r_sie.status_code == 200
    assert r_sie.json()["result"]["population_guarantee"] is False

    r_cal = client.post("/api/v2/calibration/deficit", json={"nominal_coverage": 0.90, "observed_coverage": 0.7354, "under_shift": True})
    assert r_cal.status_code == 200
    assert r_cal.json()["result"]["coverage_deficit"] == pytest.approx(0.1646)

    r_par = client.post(
        "/api/v2/pareto/evaluate",
        json={
            "candidates": [
                {"candidate_id": "A", "axis_intervals": {"p": [0.8, 0.9], "t": [1.0, 1.0]}},
                {"candidate_id": "B", "axis_intervals": {"p": [0.5, 0.6], "t": [1.0, 1.0]}},
            ]
        },
    )
    assert r_par.status_code == 200
    assert "t" in r_par.json()["result"]["axis_audit"]["non_discriminating_axes"]

    r_tr = client.post(
        "/api/v2/transport/evaluate",
        json={
            "cross_domain_losses_a_to_b": [0.5, 0.6, 0.55],
            "in_domain_losses_b_to_b": [0.25, 0.30, 0.28],
            "observed_layer": "adverse_event_reports",
            "claimed_conclusion": "primary_suspect_attribution",
            "faers_role_cod": "SS",
        },
    )
    assert r_tr.status_code == 200
    assert r_tr.json()["result"]["boundary_audit"]["admitted"] is False

    r_voi = client.post(
        "/api/v2/voi/rank",
        json={
            "candidates": [
                {
                    "source_id": "S1",
                    "description": "Independent shift cohort",
                    "target_bottleneck": "calibration",
                    "expected_loss_before": 0.20,
                    "expected_loss_after": 0.05,
                    "acquisition_cost": 1.0,
                    "shared_lineage_redundancy": 0.0,
                }
            ]
        },
    )
    assert r_voi.status_code == 200
    assert r_voi.json()["result"]["ranked_candidates"][0]["is_observed_gain"] is False


@pytest.mark.parametrize(
    "schema_file",
    [
        "scientific-estimate-v2.json",
        "identifiability-certificate-v2.json",
        "calibration-report-v2.json",
        "evidence-dossier-v3.json",
        "conditional_bridge.schema.json",
        "ensemble_record.schema.json",
        "enter_evidence_envelope.schema.json",
        "scientific_claim.schema.json",
        "scientific_host.schema.json",
    ],
)
def test_all_json_schemas_parse_and_declare_draft_schema(schema_file: str) -> None:
    raw = json.loads((REPO_ROOT / "schemas" / schema_file).read_text(encoding="utf-8"))
    assert "properties" in raw
    if schema_file.endswith("-v2.json") or schema_file.endswith("-v3.json"):
        assert "$schema" in raw


def test_registry_v04_collections_loaded() -> None:
    reg = ScientificRegistry.load()
    info = reg.verify_integrity(strict=True)
    assert info["release_codename"] == "ENTER-MOL-Λ6"
    assert info["separation_rules_enforced"] == 100
    assert info["counts"]["algorithms"] == 27
    assert info["counts"]["representations"] == 9
    assert info["counts"]["emol04_studies"] == 27
