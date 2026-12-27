"""Empirical Modulus of Continuity omega(delta) (EQ-0106) with Certificate Classification.

Never silently upgrades an empirical supremum into a universal analytical bound, and never
fabricates a zero discrepancy when an observation-distance neighborhood contains zero pairs.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError, Lifted, MissingReason


class ModulusCertificateKind(str, Enum):
    EMPIRICAL_EXACT = "EMPIRICAL_EXACT"
    EMPIRICAL_APPROXIMATE = "EMPIRICAL_APPROXIMATE"
    ANALYTICAL_BOUND = "ANALYTICAL_BOUND"
    UNESTABLISHED = "UNESTABLISHED"


@dataclass(frozen=True)
class ModulusCurvePoint:
    delta: float
    omega: Lifted[float]
    comparable_pair_count: int
    witness_pair: tuple[str, str] | None
    host_id: str
    representation_version: str
    certificate_kind: ModulusCertificateKind
    exhaustive_search: bool
    establishes: str
    does_not_establish: str

    def to_dict(self) -> dict[str, object]:
        return {
            "delta": round(self.delta, 6),
            "omega": self.omega.to_dict(),
            "comparable_pair_count": self.comparable_pair_count,
            "witness_pair": list(self.witness_pair) if self.witness_pair else None,
            "host_id": self.host_id,
            "representation_version": self.representation_version,
            "certificate_kind": self.certificate_kind.value,
            "exhaustive_search": self.exhaustive_search,
            "establishes": self.establishes,
            "does_not_establish": self.does_not_establish,
        }


def compute_empirical_modulus_curve(
    record_ids: list[str],
    observations: np.ndarray,
    targets: list[float | None],
    delta_grid: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50),
    host_id: str = "HOST-DEFAULT",
    representation_version: str = "1.0",
    exhaustive: bool = True,
    max_sampled_pairs: int = 5000,
    seed: int = 42,
) -> list[ModulusCurvePoint]:
    """Compute EQ-0106 omega(delta) = sup { |y_i - y_j| : d(Phi_i, Phi_j) <= delta }."""
    if len(record_ids) != len(targets) or observations.shape[0] != len(record_ids):
        raise EpistemicInvariantError("Mismatched lengths in compute_empirical_modulus_curve.")

    valid_indices = [
        idx
        for idx, val in enumerate(targets)
        if val is not None and math.isfinite(float(val))
    ]
    obs = np.asarray(observations, dtype=float)
    if obs.ndim == 1:
        obs = obs[:, None]

    if len(valid_indices) < 2:
        return [
            ModulusCurvePoint(
                delta=float(d),
                omega=Lifted.missing(MissingReason.EMPTY_NEIGHBOURHOOD, "Fewer than 2 finite comparable records."),
                comparable_pair_count=0,
                witness_pair=None,
                host_id=host_id,
                representation_version=representation_version,
                certificate_kind=ModulusCertificateKind.UNESTABLISHED,
                exhaustive_search=exhaustive,
                establishes="Insufficient comparable pairs in registered sample.",
                does_not_establish="Does not establish zero discrepancy or global smoothness.",
            )
            for d in delta_grid
        ]

    sub_ids = [record_ids[i] for i in valid_indices]
    sub_obs = obs[valid_indices]
    sub_y = np.asarray([float(targets[i]) for i in valid_indices], dtype=float)  # type: ignore[arg-type]

    m = len(sub_ids)
    scale = max(math.sqrt(float(sub_obs.shape[1])), 1.0)
    ui, uj = np.triu_indices(m, k=1)
    total_pairs = len(ui)

    is_exhaustive = exhaustive
    if not exhaustive and total_pairs > max_sampled_pairs:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(total_pairs, size=max_sampled_pairs, replace=False)
        ui = ui[chosen]
        uj = uj[chosen]
    elif not exhaustive:
        # Marked approximate by caller (e.g. ANN candidate list)
        is_exhaustive = False

    pair_dists = np.linalg.norm(sub_obs[ui] - sub_obs[uj], axis=-1) / scale
    pair_dy = np.abs(sub_y[ui] - sub_y[uj])

    cert = (
        ModulusCertificateKind.EMPIRICAL_EXACT
        if is_exhaustive
        else ModulusCertificateKind.EMPIRICAL_APPROXIMATE
    )

    curve: list[ModulusCurvePoint] = []
    for delta in sorted(delta_grid):
        if delta < 0.0:
            raise EpistemicInvariantError("delta must be >= 0.0")
        mask = pair_dists <= (delta + 1e-12)
        count = int(np.sum(mask))
        if count == 0:
            curve.append(
                ModulusCurvePoint(
                    delta=float(delta),
                    omega=Lifted.missing(
                        MissingReason.EMPTY_NEIGHBOURHOOD,
                        f"No comparable observation pairs within delta <= {delta}.",
                    ),
                    comparable_pair_count=0,
                    witness_pair=None,
                    host_id=host_id,
                    representation_version=representation_version,
                    certificate_kind=ModulusCertificateKind.UNESTABLISHED,
                    exhaustive_search=is_exhaustive,
                    establishes="No observed pairs fell inside this distance tolerance.",
                    does_not_establish="Missing pairs never establish omega(delta) = 0.",
                )
            )
        else:
            masked_indices = np.flatnonzero(mask)
            best_local = int(masked_indices[int(np.argmax(pair_dy[mask]))])
            sup_dy = float(pair_dy[best_local])
            w_pair = (sub_ids[int(ui[best_local])], sub_ids[int(uj[best_local])])
            est = (
                f"Demonstrates |Delta y| >= {sup_dy:.4f} within d(Phi_i, Phi_j) <= {delta} on {host_id}."
                if is_exhaustive
                else f"Approximate lower bound |Delta y| >= {sup_dy:.4f} from sampled pairs (may underestimate empirical supremum)."
            )
            curve.append(
                ModulusCurvePoint(
                    delta=float(delta),
                    omega=Lifted.of(round(sup_dy, 6)),
                    comparable_pair_count=count,
                    witness_pair=w_pair,
                    host_id=host_id,
                    representation_version=representation_version,
                    certificate_kind=cert,
                    exhaustive_search=is_exhaustive,
                    establishes=est,
                    does_not_establish="Does not establish universal analytical Lipschitz continuity outside the registered sample.",
                )
            )
    return curve
