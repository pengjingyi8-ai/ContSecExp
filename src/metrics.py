"""Detection metrics and group-level bootstrap confidence intervals."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def eer(y_true: Sequence[int], scores: Sequence[float]) -> tuple[float, float]:
    """Equal error rate and the score threshold at the closest FPR/FNR point."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("EER needs both classes")
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(thr[i])


def metrics_at_threshold(
    y_true: Sequence[int], scores: Sequence[float], threshold: float
) -> dict:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("metrics need both classes")
    e, _ = eer(y, s)
    auc = float(roc_auc_score(y, s))
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n": int(len(y)),
        "n_real": int((y == 0).sum()),
        "n_fake": int((y == 1).sum()),
        "threshold": float(threshold),
        "true_neg": int(tn),
        "false_pos": int(fp),
        "false_neg": int(fn),
        "true_pos": int(tp),
        "eer": float(e),
        "f1": float(f1),
        "auc": float(auc),
    }


def _group_index(y: np.ndarray, groups: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    out: dict[int, dict[str, np.ndarray]] = {}
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        if len(idx) == 0:
            raise ValueError(f"class {cls} is empty")
        g = groups[idx]
        out[cls] = {str(name): idx[g == name] for name in np.unique(g)}
    return out


def _resample(
    group_index: dict[int, dict[str, np.ndarray]], rng: np.random.Generator
) -> np.ndarray:
    parts: list[np.ndarray] = []
    for cls in (0, 1):
        names = list(group_index[cls].keys())
        chosen = rng.choice(names, size=len(names), replace=True)
        parts.append(np.concatenate([group_index[cls][str(n)] for n in chosen]))
    return np.concatenate(parts)


def _percentile_ci(values: list[float], ci: float) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    lo = (1.0 - ci) / 2.0 * 100.0
    hi = (1.0 - ci) / 2.0 * 100.0 + ci * 100.0
    a, b = np.percentile(np.asarray(values, dtype=float), [lo, hi])
    return float(a), float(b)


def group_bootstrap(
    y_true: Sequence[int],
    scores: Sequence[float],
    groups: Sequence[str],
    threshold: float,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict:
    """Stratified group bootstrap: resample groups within each class.

    The F1 threshold is held fixed at the value selected on val.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    g = np.asarray(groups).astype(str)
    group_index = _group_index(y, g)
    rng = np.random.default_rng(seed)
    eers: list[float] = []
    f1s: list[float] = []
    aucs: list[float] = []
    for _ in range(n_resamples):
        idx = _resample(group_index, rng)
        yb, sb = y[idx], s[idx]
        if len(np.unique(yb)) < 2:
            continue
        e, _ = eer(yb, sb)
        m = metrics_at_threshold(yb, sb, threshold)
        eers.append(e)
        f1s.append(m["f1"])
        aucs.append(m["auc"])
    eer_lo, eer_hi = _percentile_ci(eers, ci)
    f1_lo, f1_hi = _percentile_ci(f1s, ci)
    auc_lo, auc_hi = _percentile_ci(aucs, ci)
    return {
        "n_valid": len(eers),
        "eer_ci": (eer_lo, eer_hi),
        "f1_ci": (f1_lo, f1_hi),
        "auc_ci": (auc_lo, auc_hi),
    }


def paired_group_bootstrap_delta_eer(
    y_true: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    groups: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict:
    """Delta EER = EER(b) - EER(a), paired on the same resampled groups."""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    g = np.asarray(groups).astype(str)
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs equal-length score vectors")
    group_index = _group_index(y, g)
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_resamples):
        idx = _resample(group_index, rng)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        ea, _ = eer(yb, a[idx])
        eb, _ = eer(yb, b[idx])
        deltas.append(eb - ea)
    lo, hi = _percentile_ci(deltas, ci)
    return {"n_valid": len(deltas), "delta_ci": (lo, hi)}


def subset_mask(
    y: np.ndarray, source: np.ndarray, label: np.ndarray, subset: str
) -> np.ndarray:
    """all | real_vs_suno | real_vs_udio."""
    if subset == "all":
        return np.ones(len(y), dtype=bool)
    target = subset.replace("real_vs_", "")
    return (label == "real") | (source == target)
