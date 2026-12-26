"""ADMET classification and regression metrics returning `Lifted[float]` on degenerate arrays."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from entermol.core.provenance.envelope import Provenance, Result, compute_sha256
from entermol.core.schemas.lifted import Lifted, MissingReason


def evaluate_binary_classification(
    y_true: list[int],
    y_prob: list[float],
    threshold: float = 0.5,
) -> Result[dict[str, dict[str, object]]]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    if yt.size < 2 or yt.shape != yp.shape or not np.isfinite(yp).all():
        miss = Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Invalid or <2 sample binary classification array.").to_dict()
        return Result(
            value={k: miss for k in ("auroc", "auprc", "f1", "sensitivity", "specificity")},
            provenance=Provenance(engine="entermol.therapeutics.evaluation"),
        )

    preds = (yp >= threshold).astype(int)
    tp = int(((preds == 1) & (yt == 1)).sum())
    tn = int(((preds == 0) & (yt == 0)).sum())
    fp = int(((preds == 1) & (yt == 0)).sum())
    fn = int(((preds == 0) & (yt == 1)).sum())

    if len(np.unique(yt)) < 2:
        auroc = Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Single-class ground truth; AUROC undefined.")
        auprc = Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Single-class ground truth; AUPRC undefined.")
    else:
        auroc = Lifted.of(round(float(roc_auc_score(yt, yp)), 4))
        auprc = Lifted.of(round(float(average_precision_score(yt, yp)), 4))

    sens = Lifted.of(round(tp / (tp + fn), 4)) if (tp + fn) > 0 else Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Zero positives")
    spec = Lifted.of(round(tn / (tn + fp), 4)) if (tn + fp) > 0 else Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Zero negatives")
    f1 = Lifted.of(round(float(f1_score(yt, preds, zero_division=0)), 4)) if (tp + fp + fn) > 0 else Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "No positive cases")

    return Result(
        value={
            "auroc": auroc.to_dict(),
            "auprc": auprc.to_dict(),
            "f1": f1.to_dict(),
            "sensitivity": sens.to_dict(),
            "specificity": spec.to_dict(),
        },
        provenance=Provenance(
            engine="entermol.therapeutics.evaluation",
            input_sha256=compute_sha256({"y_true": y_true, "y_prob": y_prob}),
        ),
    )


def evaluate_regression(
    y_true: list[float],
    y_pred: list[float],
) -> Result[dict[str, dict[str, object]]]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size < 2 or yt.shape != yp.shape or not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        miss = Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Invalid or <2 sample regression array.").to_dict()
        return Result(
            value={k: miss for k in ("mae", "rmse", "r2", "spearman_rho")},
            provenance=Provenance(engine="entermol.therapeutics.evaluation"),
        )

    err = yp - yt
    mae = Lifted.of(round(float(np.mean(np.abs(err))), 4))
    rmse = Lifted.of(round(float(np.sqrt(np.mean(err * err))), 4))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = (
        Lifted.of(round(float(1.0 - np.sum(err * err) / ss_tot), 4))
        if ss_tot > 1e-12
        else Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Zero target variance; R^2 undefined.")
    )
    if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        sp = spearmanr(yt, yp)
        rho = Lifted.of(round(float(sp.statistic), 4))
    else:
        rho = Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Constant input vector; Spearman undefined.")

    return Result(
        value={
            "mae": mae.to_dict(),
            "rmse": rmse.to_dict(),
            "r2": r2.to_dict(),
            "spearman_rho": rho.to_dict(),
        },
        provenance=Provenance(
            engine="entermol.therapeutics.evaluation",
            input_sha256=compute_sha256({"y_true": y_true, "y_pred": y_pred}),
        ),
    )
