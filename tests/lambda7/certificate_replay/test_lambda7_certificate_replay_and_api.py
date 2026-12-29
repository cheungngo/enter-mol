"""Section 11.3 — EnterMol v1.0.0 (`ENTER-MOL-Λ7`) TRACE 3.0 Multi-Ledger, Air-Gapped 8-Check
Certificate Replay, Crosswalk Governance, CLI, FastAPI `/api/v2/*`, & `SEP-101..136` Suite.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from entermol.api.main import app
from entermol.calculus.diagnostic_synthesis import (
    HolderStageSpec,
    audit_three_ledger_assay_accounting,
    propagate_compositional_holder_uncertainty,
)
from entermol.calculus.trace import TRACE
from entermol.cli.main import main as cli_main
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.evidence.claims.separation import SEPARATION_RULES_BY_ID, SeparationRuleEngine
from entermol.registry.publications.loader import ScientificRegistry
from entermol.verification.certificate_replay import verify_trace_certificate_offline
from entermol.verification.theorem_scope import (
    audit_crosswalk_transfer_scope,
    compare_verification_provenance,
)

client = TestClient(app)


@pytest.mark.parametrize("rule_num", list(range(101, 137)))
def test_all_36_lambda7_separation_rules_registered_and_synced(rule_num: int) -> None:
    rid = f"SEP-{rule_num:03d}"
    assert rid in SEPARATION_RULES_BY_ID
    reg = ScientificRegistry.load()
    assert f"RULE-{rid}" in reg.separation_rules_catalog


def test_trace_v3_multi_ledger_and_claim_verdicts_and_8check_offline_replay() -> None:
    rows = [
        {"id": "1", "smiles": "C[C@H](O)c1ccccc1", "rep_key": "ACHIRAL_PE", "y": 8.2, "split": "train"},
        {"id": "2", "smiles": "C[C@@H](O)c1ccccc1", "rep_key": "ACHIRAL_PE", "y": 5.4, "split": "test"},
        {"id": "3", "smiles": "CCc1ccccc1", "rep_key": "ACHIRAL_EB", "y": 5.0, "censored": True, "censor_direction": "left"},
        {"id": "4", "smiles": "CCCc1ccccc1", "rep_key": "ACHIRAL_PB", "y": None},
    ]
    prob = TRACE.problem(endpoint="pIC50", host="HOST-0001", observations=rows, host_bounds=(3.0, 11.0))
    cert = prob.audit_identity().certificate().to_dict()

    assert cert["contract_version"] == "enter-mol-trace/3.0-lambda7"
    ledgers = cert["measurement_ledgers"]
    assert ledgers["exact"]["eligible_records"] == 2
    assert ledgers["interval"]["eligible_records"] == 3
    assert ledgers["missing"]["records"] == 1
    assert cert["claim_verdicts"]["observed_sample_bound"]["status"] == "VERIFIED"
    assert cert["claim_verdicts"]["interval_censored_bound"]["status"] == "PARTIAL"
    assert cert["claim_verdicts"]["population_generalization"]["status"] == "UNEVALUATED"
    assert cert["claim_verdicts"]["formal_proof"]["status"] == "UNEVALUATED"

    # Air-gapped 8-check offline replay passes 8/8 with formal_lean_kernel_compiled == False
    rep_ok = verify_trace_certificate_offline(cert)
    assert rep_ok["replay_passed"] is True
    assert rep_ok["passed_check_count"] == 8
    assert rep_ok["formal_lean_kernel_compiled"] is False

    # Tampering bar_increment or clinical_use or premature VERIFIED status fails specific checks
    tampered = copy.deepcopy(cert)
    tampered["verdict"]["bar_increment"] = 1  # type: ignore[index]
    rep_bad = verify_trace_certificate_offline(tampered)
    assert rep_bad["replay_passed"] is False
    assert rep_bad["checks"]["C8_standing_bar_increment_zero_lock"] is False


def test_compositional_holder_three_ledgers_and_theorem_scope_nonpromotion() -> None:
    comp = propagate_compositional_holder_uncertainty(
        initial_error_eps0=0.01,
        stages=[HolderStageSpec("POSE_TO_ENERGY", holder_constant_l=2.0, holder_exponent_alpha=0.5)],
    )
    assert comp["compositional_root_degradation"] is True
    assert float(comp["composed_error_upper_bound"]) == pytest.approx(0.2, abs=1e-12)

    led = audit_three_ledger_assay_accounting(2.5, 10.0, 0.5, 5.0, 1.2)
    assert led["ledgers_fungible"] is False
    assert led["all_ledgers_feasible"] is True

    sc = audit_crosswalk_transfer_scope("Em07-B", "THEOREM_TEXT_INSPECTED")
    assert sc["is_premise"] is False
    assert sc["target_guarantee_admissible"] is False
    with pytest.raises(EpistemicInvariantError):
        audit_crosswalk_transfer_scope("Em07-B", "THEOREM_TEXT_INSPECTED", is_premise=True)

    cmp_prov = compare_verification_provenance("NUMERICALLY_REPRODUCED", "PROOF_INSPECTED")
    assert cmp_prov["relation"] == "INCOMPARABLE_COMPLEMENTARY_AXES"
    assert cmp_prov["is_total_order"] is False

    # Prose overclaim checks for Lambda7 rules
    eng = SeparationRuleEngine()
    assert any(v.rule_id == "SEP-120" for v in eng.audit_prose("Passing JSON replay proves Lean compilation."))
    assert any(v.rule_id == "SEP-121" for v in eng.audit_prose("Model is algebraically identifiable therefore noise-stable."))


def test_lambda7_cli_and_fastapi_v2_endpoints(capsys) -> None:
    for args in (
        ["verify-ledger", "--strict"],
        ["grok-crosswalk"],
        ["noisy-recovery"],
        ["nuisance-observability"],
        ["replay-certificate"],
    ):
        rc = cli_main(args)
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert isinstance(payload, dict)

    r_p7 = client.get("/api/v2/programme/lambda7")
    assert r_p7.status_code == 200
    b7 = r_p7.json()["result"]
    assert b7["release_codename"] == "ENTER-MOL-Λ7"
    assert b7["version"] == "1.0.0"
    assert b7["algorithms_count"] == 51
    assert b7["separation_rules_count"] == 136
    assert b7["grok_crosswalk_count"] == 38

    r_cw = client.get("/api/v2/crosswalk/grok")
    assert r_cw.status_code == 200
    assert r_cw.json()["result"]["standing_ledger_locks"]["bar_increment"] == 0

    for post_path in (
        "/api/v2/identifiability/noisy-recovery",
        "/api/v2/identifiability/nuisance-projection",
        "/api/v2/identifiability/witness",
        "/api/v2/evidence/minimum-supply",
        "/api/v2/verification/replay-certificate",
    ):
        resp = client.post(post_path, json={})
        assert resp.status_code == 200
        assert resp.json()["provenance"]["bar_increment"] == 0
