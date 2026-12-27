"""Meta FAIR UMA (Universal Models for Atoms) reference-evaluation adapter.

Per Section 2 corrections:
  - Parameterizes checkpoint revision cleanly (e.g. `uma-s-1.2.1` and task fine-tunes) rather than
    hardcoding `uma-s-1.2` as a permanent preferred checkpoint.
  - Records `FAIR-Chemistry-License-v1` explicitly as distinct from MIT / unrestricted open-source.
  - Binds scientific task (`omol`, `omc`, `omat`, `odac`, `oc20`) and level of theory into `AtomisticConventions`.
"""
from __future__ import annotations

from entermol.atomistic.domain_audit import summarize_atomistic_domains
from entermol.atomistic.reference_sets import (
    AtomisticConventions,
    AtomisticEvaluationReport,
    AtomisticSystemObservation,
)


class UmaReferenceAdapter:
    def __init__(self, checkpoint_revision: str = "uma-s-1.2.1", task_head: str = "omol") -> None:
        self.checkpoint_revision = checkpoint_revision
        self.task_head = task_head

    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "MODEL-UMA-S-1P2P1",
            "name": f"Meta FAIR UMA ({self.checkpoint_revision})",
            "checkpoint_revision": self.checkpoint_revision,
            "task_head": self.task_head,
            "license": "FAIR-Chemistry-License-v1 (NOT equivalent to MIT; geographic & AUP restrictions apply)",
            "commercially_unrestricted": False,
        }

    def capabilities(self) -> list[str]:
        return ["atomistic_reference_report_import", "domain_stratified_mae_audit", "comparability_host_binding"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "systems" in artifact and "conventions" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]:
        conv = AtomisticConventions.model_validate(results["conventions"])
        systems = [AtomisticSystemObservation.model_validate(s) for s in results.get("systems", [])]  # type: ignore[union-attr]
        rep = AtomisticEvaluationReport(
            report_id=str(results.get("report_id", f"ATOM-REP-{run_id}")),
            model_id="MODEL-UMA-S-1P2P1",
            checkpoint_revision=str(results.get("checkpoint_revision", self.checkpoint_revision)),
            reference_dataset_id=str(results.get("reference_dataset_id", entity_id)),
            reference_dataset_version=str(results.get("reference_dataset_version", "1.0")),
            host_id=str(results["host_id"]) if results.get("host_id") else None,
            independent_evaluation=str(results.get("independent_evaluation", "PENDING")),  # type: ignore[arg-type]
            conventions=conv,
            systems=systems,
        )
        return [rep, summarize_atomistic_domains(rep)]
