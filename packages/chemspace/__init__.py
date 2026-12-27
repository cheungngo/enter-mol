"""M02 (`enter_chemspace`) — Multiscale Molecular Coverage (MMC), kNN Density & Intrinsic Dimension (Section 5)."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_distance_matrix(features_a: np.ndarray, features_b: np.ndarray | None = None, metric: str = "euclidean") -> np.ndarray:
    a = np.asarray(features_a, dtype=float)
    b = a if features_b is None else np.asarray(features_b, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or a.shape[0] == 0 or b.shape[0] == 0:
        raise EpistemicInvariantError("Invalid feature shapes in compute_distance_matrix.")
    if metric == "euclidean":
        diff = a[:, None, :] - b[None, :, :]
        return np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=2)))
    if metric == "tanimoto":
        # Binary or non-negative generalized Tanimoto distance 1 - (a.b)/(||a||^2 + ||b||^2 - a.b)
        dot = a @ b.T
        na = np.sum(a * a, axis=1, keepdims=True)
        nb = np.sum(b * b, axis=1, keepdims=True).T
        denom = np.maximum(1e-12, na + nb - dot)
        sim = np.clip(dot / denom, 0.0, 1.0)
        return 1.0 - sim
    raise EpistemicInvariantError(f"Unsupported chemical-space distance metric: {metric!r}")


def compare_library_coverage(
    reference_a: np.ndarray,
    comparison_b: np.ndarray,
    epsilons: tuple[float, ...] = (0.15, 0.30, 0.50, 0.75),
    metric: str = "tanimoto",
) -> dict[str, object]:
    """Algorithm MMC (Section 5): Asymmetric multiscale coverage C_{A->B}(eps) != C_{B->A}(eps)."""
    d_ab = compute_distance_matrix(reference_a, comparison_b, metric=metric)
    min_a_for_b = np.min(d_ab, axis=0)  # length |B|
    min_b_for_a = np.min(d_ab, axis=1)  # length |A|

    curve: list[dict[str, object]] = []
    asymmetric_detected = False
    for eps in epsilons:
        if eps < 0.0:
            raise EpistemicInvariantError("Coverage radius epsilon must be >= 0.")
        c_a_to_b = float(np.mean(min_a_for_b <= eps))
        c_b_to_a = float(np.mean(min_b_for_a <= eps))
        if abs(c_a_to_b - c_b_to_a) > 1e-6:
            asymmetric_detected = True
        curve.append(
            {
                "epsilon": round(float(eps), 6),
                "coverage_a_to_b": round(c_a_to_b, 6),
                "coverage_b_to_a": round(c_b_to_a, 6),
                "asymmetry_gap": round(c_a_to_b - c_b_to_a, 6),
            }
        )

    return {
        "algorithm": "MMC",
        "metric": metric,
        "size_a": int(d_ab.shape[0]),
        "size_b": int(d_ab.shape[1]),
        "coverage_curve": curve,
        "asymmetry_demonstrated": asymmetric_detected,
        "mean_nearest_distance_b_to_a": round(float(np.mean(min_a_for_b)), 6),
    }


def multirepresentation_coverage_vector(
    representations_a: dict[str, np.ndarray],
    representations_b: dict[str, np.ndarray],
    epsilon: float = 0.30,
    metric: str = "euclidean",
) -> dict[str, float]:
    """Compute vector C_{A->B}(eps) = [C_{phi_1}(eps), ..., C_{phi_k}(eps)]."""
    if not representations_a or set(representations_a.keys()) != set(representations_b.keys()):
        raise EpistemicInvariantError("Representation keys for A and B must match.")
    out: dict[str, float] = {}
    for rep_name in sorted(representations_a.keys()):
        cov = compare_library_coverage(
            representations_a[rep_name],
            representations_b[rep_name],
            epsilons=(epsilon,),
            metric=metric,
        )
        out[rep_name] = float(cov["coverage_curve"][0]["coverage_a_to_b"])  # type: ignore[index]
    return out


def estimate_intrinsic_dimension(features: np.ndarray) -> float:
    """Two-nearest-neighbor (TwoNN / Facco-Levina-Bickel) MLE intrinsic dimensionality estimate."""
    dmat = compute_distance_matrix(features, metric="euclidean")
    n = dmat.shape[0]
    if n < 5:
        raise EpistemicInvariantError("estimate_intrinsic_dimension requires >= 5 points.")
    np.fill_diagonal(dmat, np.inf)
    sorted_d = np.sort(dmat, axis=1)
    r1 = sorted_d[:, 0]
    r2 = sorted_d[:, 1]
    valid = (r1 > 1e-12) & (r2 > r1)
    if int(np.sum(valid)) < 3:
        return 1.0
    mu = r2[valid] / r1[valid]
    return round(float(np.sum(valid)) / float(np.sum(np.log(mu))), 6)


def estimate_local_density(features: np.ndarray, k: int = 3) -> list[float]:
    dmat = compute_distance_matrix(features, metric="euclidean")
    if dmat.shape[0] <= k or k < 1:
        raise EpistemicInvariantError("estimate_local_density requires N > k >= 1.")
    np.fill_diagonal(dmat, np.inf)
    kth = np.sort(dmat, axis=1)[:, k - 1]
    return [round(1.0 / max(float(d), 1e-6), 6) for d in kth]


def measure_scaffold_diversity(scaffolds: list[str]) -> dict[str, object]:
    if not scaffolds:
        raise EpistemicInvariantError("scaffolds list must be non-empty.")
    counts: dict[str, int] = {}
    for s in scaffolds:
        counts[s] = counts.get(s, 0) + 1
    n = float(len(scaffolds))
    probs = np.asarray([c / n for c in counts.values()], dtype=float)
    shannon = float(-np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    gini_simpson = float(1.0 - np.sum(probs * probs))
    return {
        "n_molecules": len(scaffolds),
        "unique_scaffolds": len(counts),
        "scaffold_ratio": round(len(counts) / n, 6),
        "shannon_entropy_nats": round(shannon, 6),
        "gini_simpson_diversity": round(gini_simpson, 6),
    }
