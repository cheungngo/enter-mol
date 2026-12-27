"""Domain-stratified atomistic generalization report (Section 12.5, SEP-018) and report comparator."""
from __future__ import annotations

from entermol.atomistic.comparability import check_atomistic_comparability
from entermol.atomistic.energy_metrics import compute_relative_energy_errors
from entermol.atomistic.reference_sets import AtomisticEvaluationReport
from entermol.core.provenance.envelope import Flag, Provenance, Result, compute_sha256
from entermol.core.schemas.lifted import Lifted, MissingReason

ATOMISTIC_DOMAINS: tuple[str, ...] = (
    "organic_reference_fixtures",
    "molecular_crystal_fixtures",
    "inorganic_reference_fixtures",
    "out_of_domain_fixtures",
)


def summarize_atomistic_domains(report: AtomisticEvaluationReport) -> dict[str, object]:
    """Build Section 12.5 multi-domain table keeping unmeasured domains MISSING (never 0.0)."""
    domain_rows: dict[str, dict[str, object]] = {}
    all_pred: list[float | None] = []
    all_ref: list[float | None] = []

    for dom in ATOMISTIC_DOMAINS:
        sub = [s for s in report.systems if s.domain == dom]
        if len(sub) < 2:
            miss = Lifted.missing(
                MissingReason.NOT_INDEPENDENTLY_EVALUATED,
                f"No >=2 paired reference fixtures registered in domain {dom!r}.",
            )
            domain_rows[dom] = {
                "mae": miss.to_dict(),
                "rmse": miss.to_dict(),
                "coverage": Lifted.missing(MissingReason.NOT_INDEPENDENTLY_EVALUATED, "Unmeasured domain.").to_dict()
                if not sub
                else Lifted.of(1.0).to_dict(),
                "n_systems": len(sub),
                "independent_evaluation": report.independent_evaluation,
            }
            continue

        anchor_idx = next((i for i, s in enumerate(sub) if s.is_reference_anchor), 0)
        p_list = [s.predicted_energy for s in sub]
        r_list = [s.reference_energy for s in sub]
        errs = compute_relative_energy_errors(
            p_list,
            r_list,
            pred_unit=report.conventions.energy_unit,
            ref_unit=report.conventions.energy_unit,
            target_unit=report.conventions.energy_unit,
            anchor_index=anchor_idx,
        )
        n_comp = int(errs["n_compared"])  # type: ignore[arg-type]
        cov = Lifted.of(round(n_comp / len(sub), 4)) if len(sub) > 0 else Lifted.missing(MissingReason.NOT_MEASURED)
        domain_rows[dom] = {
            "mae": errs["mae_delta_e"].to_dict(),  # type: ignore[union-attr]
            "rmse": errs["rmse_delta_e"].to_dict(),  # type: ignore[union-attr]
            "coverage": cov.to_dict(),
            "n_systems": len(sub),
            "independent_evaluation": report.independent_evaluation,
        }
        all_pred.extend(p_list)
        all_ref.extend(r_list)

    if len(all_pred) >= 2:
        agg_errs = compute_relative_energy_errors(
            all_pred,
            all_ref,
            pred_unit=report.conventions.energy_unit,
            ref_unit=report.conventions.energy_unit,
            target_unit=report.conventions.energy_unit,
            anchor_index=0,
        )
        agg_row = {
            "mae": agg_errs["mae_delta_e"].to_dict(),  # type: ignore[union-attr]
            "rmse": agg_errs["rmse_delta_e"].to_dict(),  # type: ignore[union-attr]
            "coverage": Lifted.of(round(int(agg_errs["n_compared"]) / len(all_pred), 4)).to_dict(),  # type: ignore[arg-type]
            "n_systems": len(all_pred),
            "independent_evaluation": report.independent_evaluation,
        }
    else:
        miss = Lifted.missing(MissingReason.NOT_INDEPENDENTLY_EVALUATED, "Insufficient systems for aggregate.")
        agg_row = {
            "mae": miss.to_dict(),
            "rmse": miss.to_dict(),
            "coverage": miss.to_dict(),
            "n_systems": len(all_pred),
            "independent_evaluation": report.independent_evaluation,
        }

    return {
        "report_id": report.report_id,
        "model_id": report.model_id,
        "checkpoint_revision": report.checkpoint_revision,
        "energy_unit": report.conventions.energy_unit,
        "level_of_theory": report.conventions.level_of_theory,
        "domains": domain_rows,
        "aggregate": agg_row,
        "applicable_separation_rules": ["SEP-016", "SEP-017", "SEP-018", "SEP-019"],
    }


def compare_atomistic_reports(
    left: AtomisticEvaluationReport,
    right: AtomisticEvaluationReport,
) -> Result[dict[str, object]]:
    comp = check_atomistic_comparability(left, right)
    prov = Provenance(
        engine="AtomisticComparabilityAuditor",
        engine_version="0.2.0",
        input_sha256=compute_sha256({"left": left.report_id, "right": right.report_id}),
        source_ids=(left.model_id, right.model_id),
    )
    if not comp.is_admissible:
        return Result(
            value={
                "status": "BLOCKED_INCOMPATIBLE_REFERENCE",
                "comparability": comp.to_dict(),
                "comparison_admitted": False,
                "applicable_separation_rules": ["SEP-016", "SEP-017", "SEP-018", "SEP-019"],
            },
            provenance=prov,
            flags=(Flag("ATOMISTIC_COMPARISON_BLOCKED", "SEPARATION_NOTICE", "; ".join(comp.reasons)),),
        )

    target_unit = comp.target_energy_unit
    # Convert right systems into target_unit if needed before summarizing
    right_aligned = right
    if comp.decision.value == "COMPARABLE_AFTER_UNIT_CONVERSION":
        from entermol.core.units.conversions import convert_energy

        converted_sys = [
            s.model_copy(
                update={
                    "predicted_energy": convert_energy(s.predicted_energy, right.conventions.energy_unit, target_unit)
                    if s.predicted_energy is not None
                    else None,
                    "reference_energy": convert_energy(s.reference_energy, right.conventions.energy_unit, target_unit)
                    if s.reference_energy is not None
                    else None,
                }
            )
            for s in right.systems
        ]
        right_aligned = right.model_copy(
            update={
                "conventions": right.conventions.model_copy(update={"energy_unit": target_unit}),
                "systems": converted_sys,
            }
        )

    return Result(
        value={
            "status": "COMPARISON_ADMITTED",
            "comparability": comp.to_dict(),
            "comparison_admitted": True,
            "target_energy_unit": target_unit,
            "left_summary": summarize_atomistic_domains(left),
            "right_summary": summarize_atomistic_domains(right_aligned),
            "applicable_separation_rules": ["SEP-016", "SEP-017", "SEP-018", "SEP-019"],
        },
        provenance=prov,
    )
