"""Multi-endpoint benchmark card builder (explicitly refuses single scalar global leaderboards)."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.schemas.lifted import Lifted


@dataclass(frozen=True)
class BenchmarkEntry:
    model_id: str
    dataset_id: str
    dataset_version: str
    n_total: int
    n_failed: int
    pose_accuracy_rmsd_le_2a: Lifted[float]
    posebusters_physical_validity: Lifted[float]
    calibration_ece: Lifted[float]
    reproducibility_status: str  # "reproduced" | "author_reported" | "contested"


def build_multi_endpoint_benchmark_table(entries: list[BenchmarkEntry]) -> dict[str, object]:
    return {
        "global_scalar_leaderboard": None,
        "policy": "EnterMol prohibits single global leaderboards that conflate pose accuracy, steric validity, affinity, and calibration.",
        "rows": [
            {
                "model_id": e.model_id,
                "dataset": f"{e.dataset_id}@{e.dataset_version}",
                "n_total": e.n_total,
                "n_failed_explicit": e.n_failed,
                "pose_accuracy_rmsd_le_2a": e.pose_accuracy_rmsd_le_2a.to_dict(),
                "posebusters_physical_validity": e.posebusters_physical_validity.to_dict(),
                "calibration_ece": e.calibration_ece.to_dict(),
                "reproducibility_status": e.reproducibility_status,
            }
            for e in entries
        ],
    }
