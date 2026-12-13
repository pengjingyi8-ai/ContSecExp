"""Experiment 1 (v2): temporal aggregation of MERT frame embeddings.

RQ1: how much context is needed to detect AI-generated whole songs, and does
temporal aggregation help?  We separate three contributions of an aggregator:

  * ``mean``  - uniform average over frames (non-parametric, order-free baseline)
  * ``attn``  - learned single-query attention pooling (frame weighting, order-free)
  * ``lstm``  - single-layer small LSTM (frame weighting + order-sensitive)

All three freeze MERT; only the aggregator + a logistic-regression head are
trained.  The main evaluation is on the hard cross-generator splits
(``feat_frames_64k`` + ``exp2.json``); the matched-64k split is kept only as a
saturation sanity check.

Usage:
    python -m src.exp1_aggregators --config configs/config.exp1_agg.yaml
    python -m src.exp1_aggregators --config configs/config.exp1_agg.yaml \
        --split main --window 2 --aggregator mean --bootstrap 10
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.metrics import roc_curve

from .baseline import fit_lr, load_config, resolve_root
from .data import load_manifest, load_split_dir, mask_for_ids
from .metrics import eer, group_bootstrap, metrics_at_threshold

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
    # 单线程 BLAS：与 use_deterministic_algorithms 配合，保证 CPU 上逐位可复现
    torch.set_num_threads(1)
except Exception:  # pragma: no cover - torch is optional (only attn/lstm need it)
    torch = None
    nn = None
    _HAS_TORCH = False

RESULT_COLUMNS = [
    "seed", "window", "aggregator", "eer", "f1", "auc",
    "fp", "fn", "f1_band", "f1_opt", "youden",
]
DETAIL_COLUMNS = [
    "split", "window", "aggregator", "n", "n_real", "n_fake", "threshold",
    "fp", "fn", "eer", "f1", "auc",
    "thr_band_lo", "thr_band_hi", "f1_band", "f1_opt", "youden",
    "eer_ci_low", "eer_ci_high", "f1_ci_low", "f1_ci_high",
    "auc_ci_low", "auc_ci_high",
]


# --------------------------------------------------------------------------- #
# frame loading
# --------------------------------------------------------------------------- #
def _read_track_frames(frames_dir: Path, tid: str, n_frames: int, dtype) -> np.ndarray:
    """Read the leading ``n_frames`` rows of one fp16 frame feature file."""
    f = np.load(frames_dir / f"{tid}.npy", mmap_mode="r")
    try:
        return np.asarray(f[:n_frames], dtype=dtype)
    finally:
        mm = getattr(f, "_mmap", None)
        if mm is not None:
            mm.close()


def _load_track_mean(frames_dir: Path, tid: str, n_frames: int) -> np.ndarray:
    return _read_track_frames(frames_dir, tid, n_frames, np.float32).mean(axis=0)


def _load_track_seq(frames_dir: Path, tid: str, n_frames: int, stride: int) -> np.ndarray:
    """Downsampled frame sequence, kept in fp16 to halve memory/disk."""
    f = np.load(frames_dir / f"{tid}.npy", mmap_mode="r")
    try:
        x = f[:n_frames]
        if stride > 1:
            x = x[::stride]
        # copy=True is required: the memmap is closed below, so any view would dangle.
        return np.array(x, dtype=np.float16, copy=True)
    finally:
        mm = getattr(f, "_mmap", None)
        if mm is not None:
            mm.close()


def load_mean_matrix(frames_dir: Path, ids: list[str], n_frames: int) -> np.ndarray:
    return np.stack([_load_track_mean(frames_dir, t, n_frames) for t in ids])


def load_seq_matrix(frames_dir: Path, ids: list[str], n_frames: int, stride: int) -> np.ndarray:
    return np.stack([_load_track_seq(frames_dir, t, n_frames, stride) for t in ids])


# --------------------------------------------------------------------------- #
# torch aggregators
# --------------------------------------------------------------------------- #
class AttnPool(nn.Module):
    """Single-query attention pooling (order-free, learned weighting)."""

    def __init__(self, dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * 0.01)
        self.head = nn.Linear(dim, 1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        e = torch.einsum("btd,d->bt", x, self.query)
        a = torch.softmax(e, dim=1)
        v = torch.einsum("bt,btd->bd", a, x)
        return self.head(v).squeeze(-1)


class LSTMPool(nn.Module):
    """Single-layer LSTM, last hidden state as the clip vector."""

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(-1)


def build_torch_model(dim: int, aggregator: str, hidden: int, seed: int) -> "nn.Module":
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:  # 老版本 torch 可能不支持，降级为默认（不影响正确性）
        pass
    if aggregator == "attn":
        return AttnPool(dim)
    if aggregator == "lstm":
        return LSTMPool(dim, hidden)
    raise ValueError(f"no torch aggregator for {aggregator!r}")


def train_torch(
    model: "nn.Module",
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    epochs: int,
    lr: float,
    batch: int,
    seed: int,
    verbose: bool = False,
) -> "nn.Module":
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(y_tr)
    pos = int(y_tr.sum())
    neg = n - pos
    pos_weight = torch.tensor([neg / pos]) if pos > 0 else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)

    model.train()
    for epoch in range(1, epochs + 1):
        idx = torch.randperm(n, generator=g).numpy()
        total_loss = 0.0
        nb = 0
        for i in range(0, n, batch):
            b = idx[i:i + batch]
            xb = torch.from_numpy(np.ascontiguousarray(X_tr[b], dtype=np.float32))
            yb = torch.from_numpy(y_tr[b].astype(np.float32))
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(b)
            nb += len(b)
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"    [train] epoch {epoch}/{epochs} loss={total_loss / nb:.6f}")
    model.eval()
    return model


def score_torch(model: "nn.Module", X: np.ndarray, chunk: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + chunk], dtype=np.float32))
            outs.append(model(xb).numpy())
    return np.concatenate(outs)


# --------------------------------------------------------------------------- #
# threshold band / youden helpers
# --------------------------------------------------------------------------- #
def threshold_band(y_val: np.ndarray, s_val: np.ndarray):
    """Return the val threshold interval [max real, min fake] that yields 0 errors.

    Returns ``None`` when the classes are not linearly separable on val.
    """
    neg = s_val[np.asarray(y_val, dtype=int) == 0]
    pos = s_val[np.asarray(y_val, dtype=int) == 1]
    if len(neg) == 0 or len(pos) == 0:
        return None
    if pos.min() > neg.max():
        return (float(neg.max()), float(pos.min()))
    return None


def youden_threshold(y_val: np.ndarray, s_val: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thr = roc_curve(y_val, s_val)
    j = tpr - fpr
    i = int(np.argmax(j))
    return float(thr[i]), float(j[i])


def f1_at(y: np.ndarray, s: np.ndarray, thr: float) -> float:
    pred = (np.asarray(s, dtype=float) >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


# --------------------------------------------------------------------------- #
# split resolution
# --------------------------------------------------------------------------- #
def build_split(
    cfg: dict, root: Path, manifest: pd.DataFrame, split_mode: str,
) -> dict:
    full_dir = root / cfg["data"]["splits"]["full"]
    main_splits = load_split_dir(full_dir)
    id_to_row = {t: i for i, t in enumerate(manifest["track_id"].astype(str).tolist())}
    label = manifest["label"].astype(str).to_numpy()
    source = manifest["source"].astype(str).to_numpy()

    def ids_to_mask(ids: list[str]) -> np.ndarray:
        return mask_for_ids(manifest, ids)

    if split_mode == "main":
        train_ids = main_splits["train"]
        val_ids = main_splits["val"]
        test_ids = main_splits["test"]
        out_csv = "exp1_matched.csv"
        cond = "matched_64k"
    elif split_mode in ("exp2_forward", "exp2_reverse"):
        exp2 = json.loads((root / cfg["data"]["splits"]["exp2"]).read_text(encoding="utf-8"))
        key = "forward" if split_mode == "exp2_forward" else "reverse"
        gen = "suno" if key == "forward" else "udio"
        train_ids = exp2[key]["train"]
        test_ids = exp2[key]["test"]
        # frozen main val restricted to real + the training generator (no re-split)
        val_ids = [
            t for t in main_splits["val"]
            if label[id_to_row[t]] == "real" or source[id_to_row[t]] == gen
        ]
        out_csv = f"exp1_crossgen_{key}.csv"
        cond = f"crossgen_{key}"
    elif split_mode == "distortion":
        # 失真难切分：等 C 产出失真帧级特征后在此接入（train 干净 / test 失真）。
        # 接口已留好，接入时只需提供失真帧特征目录 + 对应 splits/exp*.json。
        raise NotImplementedError(
            "distortion split 待 C 的失真帧级特征产出后补充"
        )
    else:
        raise ValueError(f"unknown split mode: {split_mode}")

    return {
        "mode": split_mode,
        "condition": cond,
        "out_csv": out_csv,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train_mask": ids_to_mask(train_ids),
        "val_mask": ids_to_mask(val_ids),
        "test_mask": ids_to_mask(test_ids),
    }


# --------------------------------------------------------------------------- #
# single-condition evaluation
# --------------------------------------------------------------------------- #
def evaluate_one(
    *,
    split: dict,
    window: int,
    aggregator: str,
    seed: int,
    cfg: dict,
    root: Path,
    art_dir: Path,
    y: np.ndarray,
    source: np.ndarray,
    label: np.ndarray,
    groups: np.ndarray,
    id_to_row: dict[str, int],
    dim: int,
    n_frames_total: int,
    no_cache: bool,
) -> tuple[dict, dict]:
    frames_dir = root / cfg["data"]["feat_frames_dir"]
    wf_map = cfg["features"]["window_frames"]
    window_frames = int(wf_map.get(window, wf_map.get(str(window))))
    stride_target = int(cfg["exp1"]["stride_target"])
    # explicit --stride wins; otherwise auto-downsample to ~stride_target frames
    stride = int(
        cfg["exp1"].get("stride_override")
        or max(1, math.ceil(window_frames / stride_target))
    )

    def subset_idx(ids):
        return np.array([id_to_row[t] for t in ids])

    tr_idx = subset_idx(split["train_ids"])
    va_idx = subset_idx(split["val_ids"])
    te_idx = subset_idx(split["test_ids"])

    boot_cfg = dict(cfg["eval"]["bootstrap"])
    clf_cfg = cfg["classifier"]

    if aggregator == "mean":
        X_tr = load_mean_matrix(frames_dir, split["train_ids"], window_frames)
        X_va = load_mean_matrix(frames_dir, split["val_ids"], window_frames)
        X_te = load_mean_matrix(frames_dir, split["test_ids"], window_frames)
        model = fit_lr(X_tr, y[tr_idx], {"classifier": clf_cfg})
        s_all_tr = model["clf"].decision_function(model["scaler"].transform(X_tr))
        s_va = model["clf"].decision_function(model["scaler"].transform(X_va))
        s_te = model["clf"].decision_function(model["scaler"].transform(X_te))
        joblib.dump(model, art_dir / f"{split['mode']}_w{window}_mean_{seed}.joblib")
    else:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for attn/lstm aggregators")
        cache = art_dir / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        base = f"{split['mode']}_w{window}_s{stride}"
        cache_paths = {k: cache / f"{base}_{k}.npy" for k in ("train", "val", "test")}
        if (not no_cache) and all(p.exists() for p in cache_paths.values()):
            X_tr = np.load(cache_paths["train"])
            X_va = np.load(cache_paths["val"])
            X_te = np.load(cache_paths["test"])
        else:
            X_tr = load_seq_matrix(frames_dir, split["train_ids"], window_frames, stride)
            X_va = load_seq_matrix(frames_dir, split["val_ids"], window_frames, stride)
            X_te = load_seq_matrix(frames_dir, split["test_ids"], window_frames, stride)
            if not no_cache:
                np.save(cache_paths["train"], X_tr)
                np.save(cache_paths["val"], X_va)
                np.save(cache_paths["test"], X_te)
        t0 = time.time()
        model = build_torch_model(dim, aggregator, int(cfg["exp1"]["lstm_hidden"]), seed)
        model = train_torch(
            model, X_tr, y[tr_idx],
            epochs=int(cfg["exp1"]["epochs"]), lr=float(cfg["exp1"]["lr"]),
            batch=int(cfg["exp1"]["batch_size"]), seed=seed,
            verbose=True,
        )
        s_va = score_torch(model, X_va)
        s_te = score_torch(model, X_te)
        s_all_tr = score_torch(model, X_tr)
        torch.save(model.state_dict(), art_dir / f"{split['mode']}_w{window}_{aggregator}_{seed}.pt")
        print(f"    [train] {aggregator} w{window} fit {time.time() - t0:.1f}s")

    thr_eer, _ = eer(y[va_idx], s_va)
    m = metrics_at_threshold(y[te_idx], s_te, thr_eer)
    band = threshold_band(y[va_idx], s_va)
    thr_youden, _ = youden_threshold(y[va_idx], s_va)

    f1_band = np.nan
    thr_band_lo = np.nan
    thr_band_hi = np.nan
    if band is not None:
        thr_band_lo, thr_band_hi = band
        f1_band = f1_at(y[te_idx], s_te, (thr_band_lo + thr_band_hi) / 2.0)
    f1_opt = f1_at(y[te_idx], s_te, thr_youden)

    # Youden's J on test at the val-youden threshold
    pred_youden = (s_te >= thr_youden).astype(int)
    tpr = float(((y[te_idx] == 1) & (pred_youden == 1)).sum() / max(1, (y[te_idx] == 1).sum()))
    fpr = float(((y[te_idx] == 0) & (pred_youden == 1)).sum() / max(1, (y[te_idx] == 0).sum()))
    youden = tpr - fpr

    ci = group_bootstrap(
        y[te_idx], s_te, groups[te_idx], thr_eer,
        n_resamples=int(boot_cfg["n_resamples"]), seed=int(boot_cfg["seed"]),
        ci=float(boot_cfg["ci"]),
    )

    result = {
        "seed": seed,
        "window": window,
        "aggregator": aggregator,
        "eer": m["eer"],
        "f1": m["f1"],
        "auc": m["auc"],
        "fp": m["false_pos"],
        "fn": m["false_neg"],
        "f1_band": f1_band,
        "f1_opt": f1_opt,
        "youden": youden,
    }
    detail = {
        "split": split["condition"],
        "window": window,
        "aggregator": aggregator,
        "n": m["n"],
        "n_real": m["n_real"],
        "n_fake": m["n_fake"],
        "threshold": m["threshold"],
        "fp": m["false_pos"],
        "fn": m["false_neg"],
        "eer": m["eer"],
        "f1": m["f1"],
        "auc": m["auc"],
        "thr_band_lo": thr_band_lo,
        "thr_band_hi": thr_band_hi,
        "f1_band": f1_band,
        "f1_opt": f1_opt,
        "youden": youden,
        "eer_ci_low": ci["eer_ci"][0],
        "eer_ci_high": ci["eer_ci"][1],
        "f1_ci_low": ci["f1_ci"][0],
        "f1_ci_high": ci["f1_ci"][1],
        "auc_ci_low": ci["auc_ci"][0],
        "auc_ci_high": ci["auc_ci"][1],
    }
    return result, detail


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.exp1_agg.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", nargs="+", default=None)
    parser.add_argument("--window", nargs="+", type=int, default=None)
    parser.add_argument("--aggregator", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(Path(args.config))
    root = resolve_root(cfg, args.data_root)
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / cfg["paths"]["results"]
    art_dir = repo_root / cfg["paths"]["artifacts"]
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    dim = int(cfg["features"]["dim"])
    n_frames_total = int(cfg["features"]["n_frames"])

    manifest = load_manifest(root, cfg["data"]["manifest"])
    track_ids = manifest["track_id"].astype(str).tolist()
    id_to_row = {t: i for i, t in enumerate(track_ids)}
    y = (manifest["label"] == "fake").astype(int).to_numpy()
    label = manifest["label"].astype(str).to_numpy()
    source = manifest["source"].astype(str).to_numpy()
    groups = manifest["group"].astype(str).to_numpy()

    splits_to_run = args.split or list(cfg["exp1"]["splits"])
    windows = args.window or list(cfg["exp1"]["windows"])
    aggregators = args.aggregator or list(cfg["exp1"]["aggregators"])
    seeds = args.seeds or list(cfg["exp1"]["seeds"])

    if args.bootstrap is not None:
        cfg["eval"]["bootstrap"]["n_resamples"] = args.bootstrap
    if args.stride is not None:
        cfg["exp1"]["stride_override"] = args.stride
    if args.epochs is not None:
        cfg["exp1"]["epochs"] = args.epochs

    print(f"[exp1] splits={splits_to_run} windows={windows} "
          f"aggregators={aggregators} seeds={seeds} root={root}")

    all_results: dict[str, list[dict]] = {s: [] for s in splits_to_run}
    all_details: list[dict] = []

    for split_mode in splits_to_run:
        split = build_split(cfg, root, manifest, split_mode)
        print(f"\n== split={split_mode} ({split['condition']}) "
              f"train={len(split['train_ids'])} val={len(split['val_ids'])} "
              f"test={len(split['test_ids'])} ==")
        for window in windows:
            for aggregator in aggregators:
                for seed in seeds:
                    key = (window, aggregator, seed)
                    print(f"  -- {split['condition']} w{window} {aggregator} seed={seed} --")
                    result, detail = evaluate_one(
                        split=split, window=window, aggregator=aggregator, seed=seed,
                        cfg=cfg, root=root, art_dir=art_dir,
                        y=y, source=source, label=label, groups=groups,
                        id_to_row=id_to_row, dim=dim, n_frames_total=n_frames_total,
                        no_cache=args.no_cache,
                    )
                    all_results[split_mode].append(result)
                    all_details.append(detail)
                    print(f"     EER={result['eer']:.6f} F1={result['f1']:.6f} "
                          f"AUC={result['auc']:.6f} FP={result['fp']} FN={result['fn']}")

    for split_mode in splits_to_run:
        df = pd.DataFrame(all_results[split_mode], columns=RESULT_COLUMNS)
        out_csv = build_split(cfg, root, manifest, split_mode)["out_csv"]
        df.to_csv(out_dir / out_csv, index=False, float_format="%.6f")
        print(f"\n[out] {out_dir / out_csv} ({len(df)} rows)")

    details = pd.DataFrame(all_details, columns=DETAIL_COLUMNS)
    details.to_csv(out_dir / "details.csv", index=False, float_format="%.6f")

    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=False,
        ).stdout.strip() or None
    except OSError:
        commit = None

    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "data_root": str(root),
        "config": cfg,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__ if _HAS_TORCH else None,
        },
        "git_commit": commit,
        "runtime_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n[exp1] done in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
