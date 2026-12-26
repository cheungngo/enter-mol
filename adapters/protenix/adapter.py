"""Protenix adapter tracking the critical v1 (Apache-2.0) vs v2 (proprietary weights) commercial license split."""
from __future__ import annotations

from entermol.core.entities.models import ApplicabilityStatus, Prediction


class ProtenixAdapter:
    def __init__(self, version: str = "v1") -> None:
        self.version = version

    def metadata(self) -> dict[str, object]:
        is_v1 = self.version == "v1"
        return {
            "model_id": "MODEL-PROTENIX-V1" if is_v1 else "MODEL-PROTENIX-V2",
            "name": f"Protenix-{self.version}",
            "weights_commercially_open": is_v1,
            "license_notice": "v1 is Apache-2.0; v2 weights are proprietary (SEP-009).",
        }

    def capabilities(self) -> list[str]:
        return ["co_folding_pose_import", "pxmeter_benchmark_import"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "iptm" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[Prediction]:
        mid = "MODEL-PROTENIX-V1" if self.version == "v1" else "MODEL-PROTENIX-V2"
        return [
            Prediction(
                id=f"PRED-{run_id}-PROTENIX-{self.version.upper()}-IPTM",
                entity_id=entity_id,
                endpoint="structural_confidence_iptm",
                value=float(results["iptm"]),  # type: ignore[arg-type]
                unit="score_0_1",
                model_id=mid,
                model_version=self.version,
                run_id=run_id,
                applicability_domain=ApplicabilityStatus.UNKNOWN,
            )
        ]
