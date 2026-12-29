"""`NEW-12` (`ALG-TRACE-SYNTH-1`) — Four-Diagnostic Compositional Hölder Synthesis, Three-Ledger
Assay Accounting, & Air-Gapped 8-Check Offline `TRACE` Certificate Replay Verifier
(`Em07-Em13-Unified-Synthesis`, `Math00-B`, `I-C`, `Enter-Lean-Export-Verifier-0`, `SEP-120`, `SEP-136`).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

from entermol.calculus.contracts import ScientificStatus
from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class HolderStageSpec:
    stage_id: str
    holder_constant_l: float
    holder_exponent_alpha: float  # in (0, 1]
    additive_stage_noise_eps: float = 0.0


def propagate_compositional_holder_uncertainty(
    initial_error_eps0: float,
    stages: list[HolderStageSpec],
) -> dict[str, object]:
    """`Em07-Em13-Unified-Synthesis`: Propagate worst-case error eps_{k} = L_k * eps_{k-1}^{alpha_k} + xi_k."""
    if not math.isfinite(initial_error_eps0) or initial_error_eps0 < 0.0:
        raise EpistemicInvariantError("initial_error_eps0 must be finite and >= 0.")
    if not stages:
        raise EpistemicInvariantError("stages must be non-empty.")

    curr_eps = float(initial_error_eps0)
    eff_alpha = 1.0
    stage_trace: list[dict[str, object]] = []
    for st in stages:
        if not (math.isfinite(st.holder_constant_l) and st.holder_constant_l >= 0.0):
            raise EpistemicInvariantError(f"Invalid holder_constant_l on stage {st.stage_id!r}.")
        if not (math.isfinite(st.holder_exponent_alpha) and 0.0 < st.holder_exponent_alpha <= 1.0):
            raise EpistemicInvariantError(f"holder_exponent_alpha must lie in (0, 1] on stage {st.stage_id!r}.")
        if not (math.isfinite(st.additive_stage_noise_eps) and st.additive_stage_noise_eps >= 0.0):
            raise EpistemicInvariantError(f"Invalid additive_stage_noise_eps on stage {st.stage_id!r}.")

        curr_eps = st.holder_constant_l * (curr_eps ** st.holder_exponent_alpha) + st.additive_stage_noise_eps
        eff_alpha *= st.holder_exponent_alpha
        stage_trace.append(
            {
                "stage_id": st.stage_id,
                "holder_constant_l": st.holder_constant_l,
                "holder_exponent_alpha": st.holder_exponent_alpha,
                "additive_stage_noise_eps": st.additive_stage_noise_eps,
                "cumulative_error_upper_bound": curr_eps,
            }
        )

    return {
        "algorithm_id": "ALG-TRACE-SYNTH-1",
        "initial_error_eps0": float(initial_error_eps0),
        "composed_error_upper_bound": curr_eps,
        "effective_composed_holder_exponent": eff_alpha,
        "compositional_root_degradation": eff_alpha < (1.0 - 1e-12),
        "stage_trace": stage_trace,
        "source_sheet": "Em07-Em13-Unified-Synthesis",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-120"],
        "bar_increment": 0,
    }


def audit_three_ledger_assay_accounting(
    sample_mass_consumed_mg: float,
     sample_stock_available_mg: float,
    compute_energy_kwh: float,
    compute_budget_kwh: float,
    discarded_complement_entropy_bits: float,
) -> dict[str, object]:
    """`I-C` & `Math00-B`: Three non-fungible resource ledgers preventing low CPU cost from masking destructive depletion."""
    vals = (
        sample_mass_consumed_mg,
        sample_stock_available_mg,
        compute_energy_kwh,
        compute_budget_kwh,
        discarded_complement_entropy_bits,
    )
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        raise EpistemicInvariantError("All three-ledger quantities must be finite and >= 0.")

    mass_ok = sample_mass_consumed_mg <= sample_stock_available_mg + 1e-12
    comp_ok = compute_energy_kwh <= compute_budget_kwh + 1e-12
    access_contract = "DESTRUCTIVE_WET_LAB_CONSUMPTION" if sample_mass_consumed_mg > 0.0 else "NON_DESTRUCTIVE_DIGITAL_RECORD"

    return {
        "algorithm_id": "ALG-TRACE-SYNTH-1",
        "access_contract": access_contract,
        "physical_sample_ledger": {
            "consumed_mg": float(sample_mass_consumed_mg),
            "available_mg": float(sample_stock_available_mg),
            "within_stock": mass_ok,
        },
        "compute_energy_ledger": {
            "consumed_kwh": float(compute_energy_kwh),
            "budget_kwh": float(compute_budget_kwh),
            "within_budget": comp_ok,
        },
        "information_complement_ledger": {
            "discarded_entropy_bits": float(discarded_complement_entropy_bits),
            "lossless_invertible": discarded_complement_entropy_bits <= 1e-12,
        },
        "ledgers_fungible": False,
        "all_ledgers_feasible": mass_ok and comp_ok,
        "source_sheets": ["I-C", "Math00-B", "Red10-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "bar_increment": 0,
    }


def verify_trace_certificate_offline(
    certificate: dict[str, object],
    raw_observations: list[dict[str, object]] | None = None,
    lean_kernel_build_digest: str | None = None,
) -> dict[str, object]:
    """`Enter-Lean-Export-Verifier-0` (`EMC06-C`, `SEP-120`, `SEP-136`): Air-gapped 8-check offline TRACE
    certificate replay verifier. Explicitly separates Python/JSON replay from Lean 4 kernel proof compilation!
    """
    if not isinstance(certificate, dict):
        raise EpistemicInvariantError("certificate must be a dictionary.")

    valid_statuses = {s.value for s in ScientificStatus}

    # C1: Snapshot digest format (and exact canonical replay if raw_observations + full inputs supplied)
    digest = certificate.get("input_snapshot_digest")
    c1_digest_ok = isinstance(digest, str) and len(digest) == 64 and all(ch in "0123456789abcdef" for ch in digest)
    if c1_digest_ok and raw_observations is not None:
        from entermol.calculus.trace import TRACE

        host_info = dict(certificate.get("host", {}))  # type: ignore[arg-type]
        gen_info = dict(certificate.get("generalization", {}))  # type: ignore[arg-type]
        ev_info = dict(certificate.get("evidence", {}))  # type: ignore[arg-type]

        def _dec_flag(st: object) -> bool | None:
            if st in ("REPORTED_AVAILABLE", "VERIFIED_AVAILABLE"):
                return True
            if st == "REPORTED_ABSENT":
                return False
            return None

        rebuilt = TRACE.problem(
            endpoint=str(certificate["endpoint"]),
            host=str(host_info.get("host_id", "")),
            observations=raw_observations,
            representation=str(certificate.get("representation", "REP-R2")),
            loss=str(certificate.get("loss", "squared_error")),
            claim_id=str(certificate.get("claim_id", "CLAIM-TRACE-0001")),
            nominal_coverage=float(dict(certificate.get("calibration", {})).get("nominal", 0.90)),  # type: ignore[arg-type]
            has_random_split=_dec_flag(gen_info.get("random_split")),
            has_scaffold_split=_dec_flag(gen_info.get("scaffold_split")),
            has_temporal_split=_dec_flag(gen_info.get("temporal_split")),
            independently_replicated=_dec_flag(ev_info.get("independent_replication_status")),
            host_registered=bool(host_info.get("registered", False)),
            host_compatible=str(host_info.get("compatibility", "CONDITIONAL")),
            compatibility_conditions_verified=bool(host_info.get("conditions_verified", False)),
        )
        rebuilt_cert = rebuilt.certificate().to_dict()
        c1_digest_ok = (rebuilt_cert["input_snapshot_digest"] == digest) and math.isclose(
            float(rebuilt_cert["identifiability"]["exact_bound"] or 0.0),  # type: ignore[index]
            float(dict(certificate.get("identifiability", {})).get("exact_bound") or 0.0),  # type: ignore[arg-type]
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

    # C2: Schema & ScientificStatus conformance
    c2_schema_ok = (
        certificate.get("schema") == "enter-mol-trace/1.0"
        and certificate.get("contract_version") in ("enter-mol-trace/2.0-lambda6", "enter-mol-trace/3.0-lambda7")
        and certificate.get("scientific_status") in valid_statuses
    )

    # C3: Strict Boolean EMCD premise closure conjunction (SEP-080 / SEP-099)
    ev_block = dict(certificate.get("evidence", {})) if isinstance(certificate.get("evidence"), dict) else {}
    closure = dict(ev_block.get("closure", {})) if isinstance(ev_block.get("closure"), dict) else {}
    p_states = dict(closure.get("premise_states", {})) if isinstance(closure.get("premise_states"), dict) else {}
    all_verified = bool(p_states) and all(v == "verified" for v in p_states.values())
    c3_closure_ok = bool(p_states) and (bool(closure.get("closed")) is all_verified)
    if certificate.get("scientific_status") == ScientificStatus.VERIFIED.value and not all_verified:
        c3_closure_ok = False

    # C4: IEEE-754 float64 fibre/recoverability consistency (SEP-088)
    ident_block = dict(certificate.get("identifiability", {})) if isinstance(certificate.get("identifiability"), dict) else {}
    eb = ident_block.get("exact_bound")
    c4_float_ok = (eb is not None) and isinstance(eb, (int, float)) and math.isfinite(float(eb)) and float(eb) >= 0.0
    if ident_block.get("population_guarantee") is not False:
        c4_float_ok = False

    # C5: Registered-host & conditional-premise alignment (SEP-082 / SEP-083)
    host_block = dict(certificate.get("host", {})) if isinstance(certificate.get("host"), dict) else {}
    host_reg = bool(host_block.get("registered", False))
    host_comp = str(host_block.get("compatibility", "UNEVALUATED"))
    host_cond = bool(host_block.get("conditions_verified", False))
    prem_host = p_states.get("PREM-HOST")
    if not host_reg or (host_comp == "CONDITIONAL" and not host_cond):
        c5_host_ok = prem_host != "verified"
    else:
        c5_host_ok = True

    # C6: Censored-record exclusion / separate interval routing (SEP-084)
    meas_block = dict(certificate.get("measurement", {})) if isinstance(certificate.get("measurement"), dict) else {}
    n_cens = int(meas_block.get("excluded_censored_records", -1))  # type: ignore[arg-type]
    obs_codes = {str(o.get("code", "")) for o in (certificate.get("open_obstructions") or []) if isinstance(o, dict)}  # type: ignore[attr-defined]
    c6_censor_ok = (
        meas_block.get("censored_pooled_as_exact") is False
        and meas_block.get("zero_imputation_performed") is False
        and (n_cens == 0 or "CENSORED_RECORDS_EXCLUDED" in obs_codes)
    )

    # C7: Clinical & synthetic-demo statement-fidelity firewall (SEP-081 / SEP-100)
    verdict_block = dict(certificate.get("verdict", {})) if isinstance(certificate.get("verdict"), dict) else {}
    c7_fidelity_ok = verdict_block.get("clinical_use") == "BLOCKED"
    if certificate.get("data_origin") == "SYNTHETIC_FIXTURE":
        c7_fidelity_ok = c7_fidelity_ok and (
            certificate.get("scientific_status") == ScientificStatus.DEMONSTRATION_ONLY.value
        )

    # C8: Standing non-promotional ledger locks (BAR_INCREMENT == 0, automatic_resolution == False)
    c8_locks_ok = (
        verdict_block.get("bar_increment") == 0
        and verdict_block.get("automatic_resolution") is False
    )

    checks = {
        "C1_snapshot_digest_integrity": c1_digest_ok,
        "C2_schema_and_status_enum": c2_schema_ok,
        "C3_strict_boolean_premise_closure": c3_closure_ok,
        "C4_float64_identifiability_bounds": c4_float_ok,
        "C5_host_registration_and_conditions": c5_host_ok,
        "C6_censored_exclusion_and_zero_imputation_guard": c6_censor_ok,
        "C7_statement_fidelity_and_clinical_block": c7_fidelity_ok,
        "C8_standing_bar_increment_zero_lock": c8_locks_ok,
    }
    all_passed = all(checks.values())
    canonical_cert_sha256 = hashlib.sha256(
        json.dumps(certificate, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    lean_compiled = bool(
        isinstance(lean_kernel_build_digest, str)
        and len(lean_kernel_build_digest) == 64
        and all(ch in "0123456789abcdef" for ch in lean_kernel_build_digest)
    )

    return {
        "algorithm_id": "ALG-TRACE-SYNTH-1",
        "replay_passed": all_passed,
        "passed_check_count": sum(1 for v in checks.values() if v),
        "total_checks": 8,
        "checks": checks,
        "certificate_sha256": canonical_cert_sha256,
        "formal_lean_kernel_compiled": lean_compiled,
        "verification_scope": "OFFLINE_PYTHON_CERTIFICATE_REPLAY_ONLY" if not lean_compiled else "REPLAY_PLUS_SUPPLIED_LEAN_DIGEST",
        "source_sheets": ["Enter-Lean-Export-Verifier-0", "Lean-Export-Comparator-Protocol-A", "Oai386-Sha-Tate-Audit-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-100", "SEP-120", "SEP-136"],
        "bar_increment": 0,
    }
