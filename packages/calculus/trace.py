"""Section 4 & 11 — Contract-Checked Unified Scientific Inference Engine: TRACE 2.0 (`ENTER-MOL-Λ6`).

Resolves all audited defects (`ALG-001`..`ALG-006`, `ALG-018`, `ALG-019`) and implements Λ6 contracts:
- `ALG-001` (`SEP-081`): `load_trace_observations` raises `FileNotFoundError` on missing files; synthetic demos use `TRACE.demo()`.
- `ALG-002` (`SEP-093`): `observed_coverage` and split flags default to `None` (`UNEVALUATED`); supports typed `CoverageEvidence`.
- `ALG-003` & `ALG-004` (`SEP-082`, `SEP-083`, `SEP-094`): Host registration requires registry verification (never `bool(host)`),
  `CONDITIONAL` compatibility requires `compatibility_conditions_verified=True`, and unperformed identity audits stay `UNEVALUATED`.
- `ALG-005` & `ALG-018` (`SEP-084`, `SEP-085`): `exact_observations` excludes censored rows from point-valued fibres and raises
  `EpistemicInvariantError` on missing `rep_key` (never inventing `K0`, `X0`, or `O0`).
- `ALG-006`: `select_numeric_bound` and categorical classification dispatch match the requested `loss`.
- `ALG-019` (`SEP-095`): Canonical SHA-256 `input_snapshot_digest` binds every stage and auto-invalidates stale caches on mutation.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from entermol.calibration.group_conformal import evaluate_coverage_deficit_summary
from entermol.calculus.closure import (
    PremiseCheckItem,
    challenge_universal_statement,
    evaluate_closure_deficit,
)
from entermol.calculus.contracts import ALGORITHM_CONTRACTS, ScientificStatus
from entermol.calculus.quotient_lattice import (
    MolecularIdentityRecord,
    build_molecular_quotient_lattice,
)
from entermol.calculus.recovery import compute_recoverability_deficit
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.loss_bounds import audit_categorical_fibres, audit_fibres


@dataclass(frozen=True)
class CoverageEvidence:
    """Provenance-backed empirical coverage record (`ALG-002`, `SEP-093`)."""

    nominal_coverage: float
    covered_count: int
    evaluated_count: int
    dataset_id: str
    split_id: str
    evaluation_run_id: str
    independently_verified: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.nominal_coverage) or not (0.0 < self.nominal_coverage < 1.0):
            raise EpistemicInvariantError("CoverageEvidence.nominal_coverage must lie strictly in (0, 1).")
        if isinstance(self.covered_count, bool) or isinstance(self.evaluated_count, bool):
            raise EpistemicInvariantError("Coverage counts must be integers, not booleans.")
        if self.evaluated_count <= 0 or self.covered_count < 0 or self.covered_count > self.evaluated_count:
            raise EpistemicInvariantError("CoverageEvidence requires 0 <= covered_count <= evaluated_count with evaluated_count > 0.")
        if not (self.dataset_id.strip() and self.split_id.strip() and self.evaluation_run_id.strip()):
            raise EpistemicInvariantError("CoverageEvidence requires non-empty dataset_id, split_id, and evaluation_run_id.")

    @property
    def empirical_coverage(self) -> float:
        return self.covered_count / float(self.evaluated_count)


def load_trace_observations(
    observations: list[dict[str, object]] | str | Path,
) -> list[dict[str, object]]:
    """Strictly load and validate TRACE observations without synthetic fallback (`ALG-001`, `SEP-081`)."""
    if isinstance(observations, (str, Path)):
        path = Path(observations)
        if not path.is_file():
            raise FileNotFoundError(f"TRACE observation file not found: {path}")
        if path.suffix.lower() != ".json":
            raise EpistemicInvariantError("Unsupported observation format; expected JSON.")
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        rows = observations

    if not isinstance(rows, list) or not rows:
        raise EpistemicInvariantError("TRACE requires a non-empty observation list.")
    if not all(isinstance(row, dict) for row in rows):
        raise EpistemicInvariantError("Every observation must be a dictionary.")

    return [copy.deepcopy(dict(row)) for row in rows]


def evidence_status(value: bool | None, audited: bool = False) -> str:
    """Three-valued split/replication availability status distinguishing reported vs audited (`ALG-002`)."""
    if value is True:
        return "VERIFIED_AVAILABLE" if audited else "REPORTED_AVAILABLE"
    if value is False:
        return "REPORTED_ABSENT"
    return "UNEVALUATED"


def host_premise_state(
    registered: bool,
    compatibility: str,
    conditions_verified: bool = False,
) -> str:
    """Strict host premise evaluation (`ALG-003`, `SEP-082`, `SEP-083`)."""
    if not registered:
        return "missing"
    if compatibility in {"IDENTICAL_HOST", "COMPATIBLE_HOST"}:
        return "verified"
    if compatibility == "CONDITIONAL":
        return "verified" if conditions_verified else "missing"
    if compatibility == "UNEVALUATED":
        return "missing"
    return "incompatible"


def exact_observations(
    rows: list[dict[str, object]],
) -> list[tuple[object, float]]:
    """Extract exact non-censored numerical measurements with explicit non-empty `rep_key` (`ALG-005`, `ALG-018`)."""
    selected: list[tuple[object, float]] = []
    for index, row in enumerate(rows):
        value = row.get("y")
        if value is None:
            continue
        if bool(row.get("censored", False)) or row.get("censor_direction") is not None:
            continue
        key = row.get("rep_key")
        if key is None or (isinstance(key, str) and key.strip() == ""):
            raise EpistemicInvariantError(f"Missing representation key at row {index} (SEP-085).")
        if isinstance(value, bool):
            raise EpistemicInvariantError(f"Boolean measurement invalid for numeric loss at row {index}.")
        numeric = float(value)  # type: ignore[arg-type]
        if not math.isfinite(numeric):
            raise EpistemicInvariantError(f"Non-finite measurement at row {index}.")
        selected.append((key, numeric))

    if not selected:
        raise EpistemicInvariantError("No eligible exact measurements after excluding missing and censored rows.")
    return selected


def exact_categorical_observations(
    rows: list[dict[str, object]],
) -> list[tuple[object, object]]:
    """Extract exact non-censored categorical observations with explicit non-empty `rep_key`."""
    selected: list[tuple[object, object]] = []
    for index, row in enumerate(rows):
        value = row.get("y")
        if value is None:
            continue
        if bool(row.get("censored", False)) or row.get("censor_direction") is not None:
            continue
        key = row.get("rep_key")
        if key is None or (isinstance(key, str) and key.strip() == ""):
            raise EpistemicInvariantError(f"Missing representation key at row {index} (SEP-085).")
        if isinstance(value, str) and value.strip() == "":
            raise EpistemicInvariantError(f"Empty categorical target label at row {index}.")
        selected.append((key, value))

    if not selected:
        raise EpistemicInvariantError("No eligible exact categorical observations.")
    return selected


def select_numeric_bound(report: dict[str, object], loss: str) -> float:
    """Dispatch the empirical fibre lower bound matching the requested loss functional (`ALG-006`)."""
    fields = {
        "squared_error": "empirical_b2_squared_bound",
        "rmse": "empirical_rmse_lower_bound",
        "absolute_error": "empirical_mae_lower_bound",
        "minimax_error": "empirical_minimax_absolute_bound",
    }
    if loss not in fields:
        raise EpistemicInvariantError(f"Unsupported numerical loss: {loss!r}")
    return float(report[fields[loss]])  # type: ignore[arg-type]


def _lookup_registered_host_ids() -> frozenset[str]:
    try:
        from entermol.registry.publications.loader import ScientificRegistry

        reg = ScientificRegistry.load()
        return frozenset(reg.hosts.keys())
    except Exception:
        return frozenset()


@dataclass(frozen=True)
class TraceCertificateReport:
    payload: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return copy.deepcopy(self.payload)

    def export(self, output_path: str | Path) -> Path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p


@dataclass
class TraceProblem:
    endpoint: str
    host: str
    observations: list[dict[str, object]]
    representation: str = "REP-R2"
    loss: str = "squared_error"
    claim_id: str = "CLAIM-TRACE-0001"
    nominal_coverage: float = 0.90
    observed_coverage: float | None = None
    coverage_evidence: CoverageEvidence | None = None
    has_random_split: bool | None = None
    has_scaffold_split: bool | None = None
    has_temporal_split: bool | None = None
    independently_replicated: bool | None = None
    host_registered: bool | None = None
    host_compatible: str = "CONDITIONAL"
    compatibility_conditions_verified: bool = False
    data_origin: str = "USER_SUPPLIED"
    _cached_snapshot_digest: str = field(default="", init=False, repr=False)
    _identity_report: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _measurement_report: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _comparability_report: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _fibre_report: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _recovery_report: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _shift_report: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _calibration_report: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _counterexamples: list[dict[str, object]] = field(default_factory=list, init=False, repr=False)
    _counterexample_query: str | None = field(default=None, init=False, repr=False)
    _premise_report: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _executed_stages: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self.observations = load_trace_observations(self.observations)
        if not math.isfinite(self.nominal_coverage) or not (0.0 < self.nominal_coverage < 1.0):
            raise EpistemicInvariantError("nominal_coverage must be finite and in (0, 1).")
        if self.observed_coverage is not None:
            if not math.isfinite(self.observed_coverage) or not (0.0 <= self.observed_coverage <= 1.0):
                raise EpistemicInvariantError("observed_coverage must be finite and in [0, 1] when provided.")
        self._cached_snapshot_digest = self._compute_snapshot_digest()

    def _compute_snapshot_digest(self) -> str:
        cov_payload = (
            {
                "nominal": self.coverage_evidence.nominal_coverage,
                "covered": self.coverage_evidence.covered_count,
                "evaluated": self.coverage_evidence.evaluated_count,
                "dataset_id": self.coverage_evidence.dataset_id,
                "split_id": self.coverage_evidence.split_id,
                "run_id": self.coverage_evidence.evaluation_run_id,
                "verified": self.coverage_evidence.independently_verified,
            }
            if self.coverage_evidence is not None
            else None
        )
        canonical = json.dumps(
            {
                "endpoint": self.endpoint,
                "host": self.host,
                "representation": self.representation,
                "loss": self.loss,
                "claim_id": self.claim_id,
                "nominal_coverage": self.nominal_coverage,
                "observed_coverage": self.observed_coverage,
                "coverage_evidence": cov_payload,
                "has_random_split": self.has_random_split,
                "has_scaffold_split": self.has_scaffold_split,
                "has_temporal_split": self.has_temporal_split,
                "independently_replicated": self.independently_replicated,
                "host_registered": self.host_registered,
                "host_compatible": self.host_compatible,
                "compatibility_conditions_verified": self.compatibility_conditions_verified,
                "data_origin": self.data_origin,
                "observations": self.observations,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _ensure_fresh_snapshot(self) -> str:
        """Invalidate any cached stage outputs if mutable fields/observations changed (`ALG-019`, `SEP-095`)."""
        self.observations = load_trace_observations(self.observations)
        live_digest = self._compute_snapshot_digest()
        if live_digest != self._cached_snapshot_digest:
            stages_to_rerun = set(self._executed_stages)
            saved_ce_query = self._counterexample_query
            self._identity_report = {}
            self._measurement_report = {}
            self._comparability_report = {}
            self._fibre_report = {}
            self._recovery_report = {}
            self._shift_report = {}
            self._calibration_report = {}
            self._counterexamples = []
            self._premise_report = {}
            self._executed_stages = set()
            self._cached_snapshot_digest = live_digest
            # Re-execute any previously explicitly invoked stages on the fresh snapshot so nothing goes stale
            if "identity" in stages_to_rerun:
                self.audit_identity()
            if "measurement" in stages_to_rerun:
                self.audit_measurement()
            if "comparability" in stages_to_rerun:
                self.audit_comparability()
            if "fibres" in stages_to_rerun:
                self.identify_fibres()
            if "recovery" in stages_to_rerun:
                self.estimate_recovery_bounds()
            if "shift" in stages_to_rerun:
                self.audit_distribution_shift()
            if "calibration" in stages_to_rerun:
                self.evaluate_calibration()
            if "counterexamples" in stages_to_rerun:
                self.find_counterexamples(saved_ce_query or "")
            if "premises" in stages_to_rerun:
                self.check_premises()
        return self._cached_snapshot_digest

    def _resolve_host_registration(self) -> bool:
        if self.host_registered is not None:
            return bool(self.host_registered)
        if not self.host or not self.host.strip():
            return False
        return self.host in _lookup_registered_host_ids()

    def audit_identity(self) -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("identity")

        explicit_smiles_rows: list[MolecularIdentityRecord] = []
        missing_smiles_count = 0
        for i, r in enumerate(self.observations):
            raw_s = r.get("smiles")
            if not isinstance(raw_s, str) or not raw_s.strip():
                missing_smiles_count += 1
                continue
            y_raw = r.get("y")
            y_num = (
                float(y_raw)  # type: ignore[arg-type]
                if (y_raw is not None and not isinstance(y_raw, bool) and isinstance(y_raw, (int, float)) and math.isfinite(float(y_raw)))
                else None
            )
            explicit_smiles_rows.append(
                MolecularIdentityRecord(
                    record_id=str(r.get("id", f"REC-{i}")),
                    raw_smiles=raw_s.strip(),
                    endpoint_value=y_num,
                    split=str(r["split"]) if r.get("split") is not None else None,
                )
            )

        if not explicit_smiles_rows:
            self._identity_report = {
                "policy": "MQL_v2_explicit_structures_only",
                "status": "MISSING_STRUCTURES",
                "missing_smiles_count": missing_smiles_count,
                "synthetic_smiles_substituted": False,
                "input_snapshot_digest": digest,
            }
            return self

        mql = build_molecular_quotient_lattice(explicit_smiles_rows)
        parent_leak = int(mql["policies"]["parent"]["cross_split_leakage_classes"])  # type: ignore[index]
        if missing_smiles_count > 0:
            status = "PARTIAL"
        elif parent_leak > 0:
            status = "CROSS_SPLIT_LEAKAGE_DETECTED"
        else:
            status = "VERIFIED"

        self._identity_report = {
            "policy": "MQL_v2_explicit_structures_only",
            "status": status,
            "evaluated_structures": len(explicit_smiles_rows),
            "missing_smiles_count": missing_smiles_count,
            "cross_split_parent_leakage_classes": parent_leak,
            "synthetic_smiles_substituted": False,
            "summary": mql["policies"],
            "input_snapshot_digest": digest,
        }
        return self

    def audit_measurement(self) -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("measurement")
        n_total = len(self.observations)
        n_censored = sum(1 for r in self.observations if bool(r.get("censored", False)) or r.get("censor_direction") is not None)
        n_missing = sum(1 for r in self.observations if r.get("y") is None)
        n_exact = n_total - n_missing - sum(
            1 for r in self.observations if r.get("y") is not None and (bool(r.get("censored", False)) or r.get("censor_direction") is not None)
        )
        self._measurement_report = {
            "endpoint": self.endpoint,
            "total_records": n_total,
            "eligible_exact_records": n_exact,
            "excluded_censored_records": n_censored,
            "excluded_missing_records": n_missing,
            "complete_dataset_exact": (n_censored == 0 and n_missing == 0),
            "censored_pooled_as_exact": False,
            "zero_imputation_performed": False,
            "input_snapshot_digest": digest,
        }
        return self

    def audit_comparability(self) -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("comparability")
        reg_ok = self._resolve_host_registration()
        p_state = host_premise_state(reg_ok, self.host_compatible, self.compatibility_conditions_verified)
        self._comparability_report = {
            "host_id": self.host,
            "registered": reg_ok,
            "compatibility": self.host_compatible,
            "conditions_verified": self.compatibility_conditions_verified,
            "premise_state": p_state,
            "input_snapshot_digest": digest,
        }
        return self

    def identify_fibres(self) -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("fibres")
        if self.loss in ("classification_error", "zero_one_error"):
            cat_obs = exact_categorical_observations(self.observations)
            cert = dict(audit_categorical_fibres(cat_obs))
            cert["selected_loss"] = self.loss
            cert["selected_exact_bound"] = float(cert["empirical_01_error_lower_bound"])  # type: ignore[arg-type]
            cert["input_snapshot_digest"] = digest
            self._fibre_report = cert
        else:
            num_obs = exact_observations(self.observations)
            cert_n = dict(audit_fibres(num_obs))
            cert_n["selected_loss"] = self.loss
            cert_n["selected_exact_bound"] = select_numeric_bound(cert_n, self.loss)
            cert_n["input_snapshot_digest"] = digest
            self._fibre_report = cert_n
        return self

    def estimate_recovery_bounds(self) -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("recovery")
        if self.loss != "squared_error":
            self._recovery_report = {
                "empirical_recoverability_deficit": None,
                "nested_information_verified": None,
                "status": "LOSS_NOT_SQUARED_ERROR",
                "input_snapshot_digest": digest,
            }
            return self

        eligible_rows = [
            r
            for r in self.observations
            if r.get("y") is not None and not bool(r.get("censored", False)) and r.get("censor_direction") is None
        ]
        if len(eligible_rows) < 2:
            self._recovery_report = {
                "empirical_recoverability_deficit": None,
                "nested_information_verified": None,
                "status": "INSUFFICIENT_EXACT_OBSERVATIONS",
                "input_snapshot_digest": digest,
            }
            return self

        fine_keys: list[str] = []
        coarse_keys: list[object] = []
        ys: list[float] = []
        for idx, r in enumerate(eligible_rows):
            rk = r.get("rep_key")
            if rk is None or (isinstance(rk, str) and rk.strip() == ""):
                raise EpistemicInvariantError(f"Missing representation key at eligible row {idx} (SEP-085).")
            fk = r.get("state_key") or r.get("smiles")
            if not isinstance(fk, str) or not fk.strip():
                self._recovery_report = {
                    "empirical_recoverability_deficit": None,
                    "nested_information_verified": None,
                    "status": "MISSING_FINE_STATE_KEYS",
                    "input_snapshot_digest": digest,
                }
                return self
            fine_keys.append(fk.strip())
            coarse_keys.append(rk)
            ys.append(float(r["y"]))  # type: ignore[arg-type]

        rec = dict(compute_recoverability_deficit(fine_keys, coarse_keys, ys))
        rec["input_snapshot_digest"] = digest
        self._recovery_report = rec
        return self

    def audit_distribution_shift(self) -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("shift")
        self._shift_report = {
            "random_split": evidence_status(self.has_random_split),
            "scaffold_split": evidence_status(self.has_scaffold_split),
            "temporal_split": evidence_status(self.has_temporal_split),
            "input_snapshot_digest": digest,
        }
        return self

    def evaluate_calibration(self) -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("calibration")
        if self.coverage_evidence is not None:
            obs_cov = self.coverage_evidence.empirical_coverage
            nom_cov = self.coverage_evidence.nominal_coverage
            cal = evaluate_coverage_deficit_summary(nom_cov, obs_cov, under_shift=True)
            prov = "VERIFIED_EVIDENCE_RECORD" if self.coverage_evidence.independently_verified else "REPORTED_EVIDENCE_RECORD"
            self._calibration_report = {
                "nominal": nom_cov,
                "observed": obs_cov,
                "covered_count": self.coverage_evidence.covered_count,
                "evaluated_count": self.coverage_evidence.evaluated_count,
                "dataset_id": self.coverage_evidence.dataset_id,
                "split_id": self.coverage_evidence.split_id,
                "evaluation_run_id": self.coverage_evidence.evaluation_run_id,
                "provenance": prov,
                "coverage_deficit": cal["coverage_deficit"],
                "status": "FAILED" if cal["blocking_gate_triggered"] else ("VERIFIED" if self.coverage_evidence.independently_verified else "REPORTED_WITHIN_TOLERANCE"),
                "input_snapshot_digest": digest,
            }
        elif self.observed_coverage is not None:
            cal = evaluate_coverage_deficit_summary(self.nominal_coverage, self.observed_coverage, under_shift=True)
            self._calibration_report = {
                "nominal": self.nominal_coverage,
                "observed": self.observed_coverage,
                "provenance": "USER_REPORTED",
                "coverage_deficit": cal["coverage_deficit"],
                "status": "FAILED" if cal["blocking_gate_triggered"] else "USER_REPORTED_WITHIN_TOLERANCE",
                "input_snapshot_digest": digest,
            }
        else:
            self._calibration_report = {
                "nominal": self.nominal_coverage,
                "observed": None,
                "provenance": "UNEVALUATED",
                "coverage_deficit": None,
                "status": "UNEVALUATED",
                "input_snapshot_digest": digest,
            }
        return self

    def find_counterexamples(self, claim_statement: str = "") -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("counterexamples")
        self._counterexample_query = claim_statement
        self._counterexamples = challenge_universal_statement(claim_statement) if claim_statement.strip() else []
        return self

    def check_premises(self) -> TraceProblem:
        digest = self._ensure_fresh_snapshot()
        self._executed_stages.add("premises")
        if not self._comparability_report:
            self.audit_comparability()
        if not self._calibration_report:
            self.evaluate_calibration()

        host_state = str(self._comparability_report["premise_state"])
        identity_status = str(self._identity_report.get("status", "UNEVALUATED"))
        if identity_status == "VERIFIED":
            identity_state = "verified"
        elif identity_status == "CROSS_SPLIT_LEAKAGE_DETECTED":
            identity_state = "contradicted"
        else:
            identity_state = "missing"

        cal_status = str(self._calibration_report.get("status", "UNEVALUATED"))
        if cal_status == "VERIFIED":
            cal_state = "verified"
        elif cal_status == "FAILED":
            cal_state = "contradicted"
        else:
            # USER_REPORTED_WITHIN_TOLERANCE or UNEVALUATED cannot satisfy strict VERIFIED premise (SEP-093)!
            cal_state = "missing"

        temporal_state = "verified" if self.has_temporal_split is True else "missing"
        rep_state = "verified" if self.independently_replicated is True else "missing"

        items = [
            PremiseCheckItem("PREM-HOST", host_state),
            PremiseCheckItem("PREM-IDENTITY", identity_state),
            PremiseCheckItem("PREM-TEMPORAL-SPLIT", temporal_state),
            PremiseCheckItem("PREM-SHIFT-CALIBRATION", cal_state),
            PremiseCheckItem("PREM-INDEPENDENT-REPLICATION", rep_state),
        ]
        prem = dict(evaluate_closure_deficit(self.claim_id, items))
        prem["premise_states"] = {it.premise_id: it.state for it in items}
        prem["input_snapshot_digest"] = digest
        self._premise_report = prem
        return self

    def certificate(self) -> TraceCertificateReport:
        digest = self._ensure_fresh_snapshot()
        if not self._measurement_report:
            self.audit_measurement()
        if not self._comparability_report:
            self.audit_comparability()
        if not self._fibre_report:
            self.identify_fibres()
        if not self._recovery_report:
            self.estimate_recovery_bounds()
        if not self._shift_report:
            self.audit_distribution_shift()
        if not self._calibration_report:
            self.evaluate_calibration()
        # NOTE: audit_identity() is NOT silently fabricated if unperformed (`ALG-004`, `SEP-094`)!
        self.check_premises()

        # Verify every populated stage report matches the live input snapshot digest (`ALG-019`, `SEP-095`)
        for stage_name, rep in (
            ("measurement", self._measurement_report),
            ("comparability", self._comparability_report),
            ("fibres", self._fibre_report),
            ("recovery", self._recovery_report),
            ("shift", self._shift_report),
            ("calibration", self._calibration_report),
            ("premises", self._premise_report),
        ):
            if rep.get("input_snapshot_digest") != digest:
                raise EpistemicInvariantError(f"Snapshot digest mismatch in TRACE stage {stage_name!r} (SEP-095).")
        if self._identity_report and self._identity_report.get("input_snapshot_digest") != digest:
            raise EpistemicInvariantError("Snapshot digest mismatch in TRACE stage 'identity' (SEP-095).")

        is_cat = self.loss in ("classification_error", "zero_one_error")
        if is_cat:
            exact_cat = exact_categorical_observations(self.observations)
            y_hat_summary: dict[str, object] = {
                "n_observed_exact": len(exact_cat),
                "n_excluded_censored": self._measurement_report["excluded_censored_records"],
                "n_excluded_missing": self._measurement_report["excluded_missing_records"],
                "sample_mean": None,
            }
            singleton_frac = (
                1.0
                if int(self._fibre_report["collision_fibres"]) == 0  # type: ignore[arg-type]
                else (int(self._fibre_report["unique_fibres"]) - int(self._fibre_report["collision_fibres"])) / float(self._fibre_report["unique_fibres"])  # type: ignore[arg-type]
            )
        else:
            exact_num = exact_observations(self.observations)
            ys = [v for _, v in exact_num]
            y_hat_summary = {
                "sample_mean": float(np.mean(ys)),
                "n_observed": len(ys),
                "n_excluded_censored": self._measurement_report["excluded_censored_records"],
                "n_excluded_missing": self._measurement_report["excluded_missing_records"],
            }
            singleton_frac = float(self._fibre_report["singleton_fraction"])  # type: ignore[arg-type]

        identity_status = str(self._identity_report.get("status", "UNEVALUATED"))
        identity_policy = str(self._identity_report.get("policy", "UNPERFORMED"))

        unresolved_count = int(self._premise_report["required_premises"]) - int(self._premise_report["verified"])  # type: ignore[arg-type]
        strict_closed = bool(self._premise_report["closed"])
        is_demo = self.data_origin == "SYNTHETIC_FIXTURE"

        # Construct Λ6 Established Results vs Open Obstructions
        established: list[str] = [
            f"Observed-sample {self.loss} fibre lower bound computed over {self._measurement_report['eligible_exact_records']} exact observations."
        ]
        if self._recovery_report.get("nested_information_verified") is True:
            established.append("Exact nested squared-loss Pythagorean recoverability deficit verified.")
        if identity_status == "VERIFIED":
            established.append("Molecular Quotient Lattice (MQL) structure identity and cross-split disjointness verified.")

        obstructions: list[dict[str, str]] = []
        if is_demo:
            obstructions.append({"code": "SYNTHETIC_FIXTURE", "rule": "SEP-081", "detail": "Demonstration fixture data cannot establish empirical scientific claims."})
        if not bool(self._comparability_report["registered"]):
            obstructions.append({"code": "UNREGISTERED_HOST", "rule": "SEP-082", "detail": f"Host {self.host!r} is not verified in ScientificRegistry."})
        elif self.host_compatible == "CONDITIONAL" and not self.compatibility_conditions_verified:
            obstructions.append({"code": "UNVERIFIED_HOST_CONDITIONS", "rule": "SEP-083", "detail": "Host compatibility is CONDITIONAL without verified bridging conditions."})
        if identity_status != "VERIFIED":
            obstructions.append({"code": f"IDENTITY_{identity_status}", "rule": "SEP-094", "detail": f"Identity audit status is {identity_status!r}."})
        if int(self._measurement_report["excluded_censored_records"]) > 0:  # type: ignore[arg-type]
            obstructions.append({"code": "CENSORED_RECORDS_EXCLUDED", "rule": "SEP-084", "detail": "Censored measurements were excluded from point-valued fibre bounds and require interval analysis."})
        if self._recovery_report.get("status") == "NON_NESTED_INFORMATION":
            obstructions.append({"code": "NON_NESTED_REPRESENTATION", "rule": "SEP-086", "detail": "Representation partition does not refine fine state keys; recoverability deficit is undefined."})
        cal_st = str(self._calibration_report.get("status", "UNEVALUATED"))
        if cal_st != "VERIFIED":
            obstructions.append({"code": f"CALIBRATION_{cal_st}", "rule": "SEP-093", "detail": f"Calibration status is {cal_st!r} (provenance: {self._calibration_report.get('provenance')})."})

        if is_demo:
            sci_status = ScientificStatus.DEMONSTRATION_ONLY.value
            research_use = "DEMONSTRATION_ONLY"
        elif int(self._premise_report.get("contradicted", 0)) > 0:  # type: ignore[arg-type]
            sci_status = ScientificStatus.CONTRADICTED.value
            research_use = "EXPLORATORY"
        elif int(self._premise_report.get("incompatible", 0)) > 0:  # type: ignore[arg-type]
            sci_status = ScientificStatus.INCOMPATIBLE.value
            research_use = "BLOCKED_INCOMPATIBLE_HOST"
        elif strict_closed:
            sci_status = ScientificStatus.VERIFIED.value
            research_use = "SUPPORTED_WITHIN_HOST"
        else:
            sci_status = ScientificStatus.PARTIAL.value
            research_use = "EXPLORATORY"

        cert: dict[str, object] = {
            "schema": "enter-mol-trace/1.0",
            "contract_version": "enter-mol-trace/2.0-lambda6",
            "contract_id": ALGORITHM_CONTRACTS["TRACE"].algorithm_id,
            "input_snapshot_digest": digest,
            "data_origin": self.data_origin,
            "scientific_status": sci_status,
            "claim_id": self.claim_id,
            "endpoint": self.endpoint,
            "representation": self.representation,
            "loss": self.loss,
            "target_estimate_summary": y_hat_summary,
            "measurement": self._measurement_report,
            "host": {
                "host_id": self.host,
                "registered": bool(self._comparability_report["registered"]),
                "compatibility": self.host_compatible,
                "conditions_verified": self.compatibility_conditions_verified,
            },
            "identity": {
                "policy": identity_policy,
                "status": identity_status,
            },
            "identifiability": {
                "selected_loss": self.loss,
                "exact_bound": self._fibre_report.get("selected_exact_bound"),
                "minimax_bound": self._fibre_report.get("empirical_minimax_absolute_bound"),
                "recoverability_deficit": self._recovery_report.get("empirical_recoverability_deficit"),
                "empirical_risk_contrast": self._recovery_report.get("empirical_risk_contrast"),
                "singleton_fraction": singleton_frac,
                "population_guarantee": False,
                "status": "PARTIAL" if singleton_frac < 1.0 else "NO_SAMPLE_COLLISION",
            },
            "generalization": {
                "random_split": self._shift_report["random_split"],
                "scaffold_split": self._shift_report["scaffold_split"],
                "temporal_split": self._shift_report["temporal_split"],
            },
            "calibration": {
                "nominal": self._calibration_report["nominal"],
                "observed": self._calibration_report["observed"],
                "provenance": self._calibration_report["provenance"],
                "coverage_deficit": self._calibration_report["coverage_deficit"],
                "status": self._calibration_report["status"],
            },
            "counterexamples_surfaced": len(self._counterexamples),
            "candidate_counterexamples": list(self._counterexamples),
            "evidence": {
                "independent_replication": bool(self.independently_replicated is True),
                "independent_replication_status": evidence_status(self.independently_replicated),
                "unresolved_premises": unresolved_count,
                "closure": self._premise_report,
            },
            "established_results": established,
            "open_obstructions": obstructions,
            "verdict": {
                "data_origin": self.data_origin,
                "research_use": research_use,
                "clinical_use": "BLOCKED",
                "external_validation": False if is_demo else bool(self.independently_replicated is True),
                "automatic_resolution": False,
                "bar_increment": 0,
            },
        }
        return TraceCertificateReport(cert)


class TRACE:
    """Entrypoint namespace matching `TRACE.problem(...)` and explicit `TRACE.demo(...)` (`ALG-001`, `ALG-002`)."""

    @staticmethod
    def problem(
        endpoint: str,
        host: str,
        observations: list[dict[str, object]] | str | Path,
        representation: str = "REP-R2",
        loss: str = "squared_error",
        claim_id: str = "CLAIM-TRACE-0001",
        nominal_coverage: float = 0.90,
        observed_coverage: float | None = None,
        coverage_evidence: CoverageEvidence | None = None,
        has_random_split: bool | None = None,
        has_scaffold_split: bool | None = None,
        has_temporal_split: bool | None = None,
        independently_replicated: bool | None = None,
        host_registered: bool | None = None,
        host_compatible: str = "CONDITIONAL",
        compatibility_conditions_verified: bool = False,
    ) -> TraceProblem:
        obs_rows = load_trace_observations(observations)
        return TraceProblem(
            endpoint=endpoint,
            host=host,
            observations=obs_rows,
            representation=representation,
            loss=loss,
            claim_id=claim_id,
            nominal_coverage=nominal_coverage,
            observed_coverage=observed_coverage,
            coverage_evidence=coverage_evidence,
            has_random_split=has_random_split,
            has_scaffold_split=has_scaffold_split,
            has_temporal_split=has_temporal_split,
            independently_replicated=independently_replicated,
            host_registered=host_registered,
            host_compatible=host_compatible,
            compatibility_conditions_verified=compatibility_conditions_verified,
            data_origin="USER_SUPPLIED",
        )

    @staticmethod
    def demo(
        endpoint: str = "pKi_demo_chiral_series",
        host: str = "HOST-DEMO-SYNTHETIC",
        representation: str = "REP-R2",
        loss: str = "squared_error",
        claim_id: str = "CLAIM-TRACE-DEMO",
    ) -> TraceProblem:
        """Explicit demonstration builder permanently marked `SYNTHETIC_FIXTURE` / `DEMONSTRATION_ONLY` (`ALG-001`)."""
        demo_rows: list[dict[str, object]] = [
            {"id": "DEMO-1R", "smiles": "C[C@H](O)c1ccccc1", "rep_key": "ACHIRAL_PHENYLETHANOL", "y": 8.4, "split": "train"},
            {"id": "DEMO-1S", "smiles": "C[C@@H](O)c1ccccc1", "rep_key": "ACHIRAL_PHENYLETHANOL", "y": 5.1, "split": "test"},
            {"id": "DEMO-2", "smiles": "CCc1ccccc1", "rep_key": "ACHIRAL_ETHYLBENZENE", "y": 4.9, "split": "train"},
            {"id": "DEMO-3", "smiles": "CCCc1ccccc1", "rep_key": "ACHIRAL_PROPYLBENZENE", "y": 5.3, "split": "test"},
        ]
        return TraceProblem(
            endpoint=endpoint,
            host=host,
            observations=demo_rows,
            representation=representation,
            loss=loss,
            claim_id=claim_id,
            nominal_coverage=0.90,
            observed_coverage=None,
            has_random_split=None,
            has_scaffold_split=None,
            has_temporal_split=None,
            independently_replicated=None,
            host_registered=False,
            host_compatible="CONDITIONAL",
            compatibility_conditions_verified=False,
            data_origin="SYNTHETIC_FIXTURE",
        )
