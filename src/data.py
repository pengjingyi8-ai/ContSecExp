"""Manifest, frozen splits and cached MERT features."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "track_id", "song_id", "label", "source", "group", "split",
]
SPLITS = ("train", "val", "test")


def load_manifest(root: Path, rel_path: str) -> pd.DataFrame:
    path = Path(root) / rel_path
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(
        path,
        low_memory=False,
        dtype={"track_id": str, "song_id": str, "group": str},
    )
    df["track_id"] = df["track_id"].astype(str)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df


def load_ids(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_split_dir(path: Path) -> dict[str, list[str]]:
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"split dir not found: {path}")
    return {name: load_ids(path / f"{name}.txt") for name in SPLITS}


def load_features(feat_dir: Path, track_ids: Sequence[str], dim: int) -> np.ndarray:
    """Load cached mean features in the given order.

    Raises if any file is missing or has an unexpected shape/dtype.
    """
    feat_dir = Path(feat_dir)
    feats: list[np.ndarray] = []
    missing: list[str] = []
    bad: list[tuple[str, tuple[int, ...], str]] = []
    for tid in track_ids:
        path = feat_dir / f"{tid}.npy"
        if not path.exists():
            missing.append(tid)
            continue
        x = np.load(path)
        if x.shape != (dim,) or x.dtype != np.float32:
            bad.append((tid, x.shape, str(x.dtype)))
        feats.append(x)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} feature files missing, e.g. {missing[:5]}"
        )
    if bad:
        raise ValueError(f"{len(bad)} feature files malformed, e.g. {bad[:5]}")
    return np.stack(feats)


def index_map(manifest: pd.DataFrame) -> dict[str, int]:
    return {tid: i for i, tid in enumerate(manifest["track_id"])}


def mask_for_ids(manifest: pd.DataFrame, ids: Sequence[str]) -> np.ndarray:
    id_to_idx = index_map(manifest)
    unknown = [tid for tid in ids if tid not in id_to_idx]
    if unknown:
        raise KeyError(f"{len(unknown)} split ids not in manifest, e.g. {unknown[:5]}")
    mask = np.zeros(len(manifest), dtype=bool)
    mask[[id_to_idx[tid] for tid in ids]] = True
    return mask
