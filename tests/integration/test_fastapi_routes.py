from __future__ import annotations

from fastapi.testclient import TestClient

from entermol.api.main import app


def test_fastapi_endpoints_and_epistemic_headers() -> None:
    client = TestClient(app)

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.headers["X-EnterMol-Bar-Increment"] == "0"
    assert "EnterMol Companion" in root_res.text

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["integrity"]["verified"] is True

    for mode in ("grounded", "develop", "plain"):
        ask_res = client.post(
            "/api/v1/ask",
            json={"question": "How reliable is Boltz-2 affinity prediction and 40 ns MD stability?", "mode": mode},
        )
        assert ask_res.status_code == 200
        body = ask_res.json()
        assert body["bar_increment"] == 0
        assert body["review"]["approved"] is True
        assert len(body["citations"]) >= 1

    mol_res = client.post("/api/v1/chemistry/analyze", json={"smiles": "c1ccccc1O", "name": "Phenol"})
    assert mol_res.status_code == 200
    assert mol_res.json()["result"]["value"]["molecular_formula"] == "C6H6O"

    prob_res = client.get("/api/v1/problems")
    assert prob_res.status_code == 200
    assert len(prob_res.json()["problems"]) == 16

    conn_res = client.get("/api/v1/connections")
    assert conn_res.status_code == 200
    assert len(conn_res.json()["contradictions"]) >= 1

    pil_res = client.post("/api/v1/hypotheses/recalculate", json={"hypothesis_id": "HYP-0002", "parameters": {"scaffold_overlap": 0.8}})
    assert pil_res.status_code == 200
    assert pil_res.json()["promoted"] is False
