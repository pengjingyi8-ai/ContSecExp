"""Dataset and frozen-split validation.

Any failure raises; the caller must not train on a dataset that fails here.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .data import SPLITS, load_split_dir


def _as_sets(splits: dict[str, Sequence[str]], ids: set[str]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for name, values in splits.items():
        vals = [str(v) for v in values]
        if len(vals) != len(set(vals)):
            raise ValueError(f"splits/{name}: duplicate track_id")
        unknown = set(vals) - ids
        if unknown:
            raise ValueError(
                f"splits/{name}: {len(unknown)} ids not in manifest, e.g. {list(unknown)[:5]}"
            )
        out[name] = set(vals)
    return out


def validate_dataset(
    manifest: pd.DataFrame,
    split_dir: Path,
    feat_dir: Path,
    dim: int,
    *,
    name: str,
    expected_rows: int | None = None,
    require_full_coverage: bool = True,
    check_manifest_column: bool = True,
) -> dict:
    """Validate manifest, one split variant, and feature coverage."""
    if expected_rows is not None and len(manifest) != expected_rows:
        raise ValueError(f"manifest rows={len(manifest)}, expected {expected_rows}")
    if manifest["track_id"].duplicated().any():
        raise ValueError("duplicate track_id in manifest")
    if manifest["group"].isna().any():
        raise ValueError("manifest 'group' has missing values")
    labels = set(manifest["label"].unique())
    if not labels <= {"real", "fake"}:
        raise ValueError(f"unexpected labels: {labels}")

    ids = set(manifest["track_id"])
    splits = _as_sets(load_split_dir(split_dir), ids)

    for a, b in combinations(SPLITS, 2):
        inter = splits[a] & splits[b]
        if inter:
            raise ValueError(f"[{name}] {a}/{b} overlap: {len(inter)} ids")

    union = set().union(*splits.values())
    if require_full_coverage:
        if union != ids:
            raise ValueError(
                f"[{name}] splits cover {len(union)}/{len(ids)} manifest ids"
            )
    else:
        missing = ids - union
        excluded = manifest[manifest["track_id"].isin(missing)]
        if len(excluded) and set(excluded["label"]) != {"real"}:
            raise ValueError(f"[{name}] excluded ids include non-real labels")
        if len(missing) and len(missing) != len(excluded):
            raise ValueError(f"[{name}] excluded ids inconsistent with manifest")

    if check_manifest_column:
        for split_name, values in splits.items():
            got = set(
                manifest.loc[
                    manifest["split"].astype(str).str.lower() == split_name, "track_id"
                ]
            )
            if got != values:
                raise ValueError(
                    f"[{name}] manifest 'split' column != splits/{split_name}.txt"
                )

    # Group leakage: real by artist, fake by id; song_id across all labels.
    for a, b in combinations(SPLITS, 2):
        for label in ("real", "fake"):
            ga = set(manifest.loc[manifest["track_id"].isin(splits[a]) & (manifest["label"] == label), "group"])
            gb = set(manifest.loc[manifest["track_id"].isin(splits[b]) & (manifest["label"] == label), "group"])
            if ga & gb:
                raise ValueError(
                    f"[{name}] {label} group leak {a}/{b}: {len(ga & gb)} groups"
                )
        sa = set(manifest.loc[manifest["track_id"].isin(splits[a]), "song_id"])
        sb = set(manifest.loc[manifest["track_id"].isin(splits[b]), "song_id"])
        if sa & sb:
            raise ValueError(f"[{name}] song_id leak {a}/{b}: {len(sa & sb)} songs")

    feat_dir = Path(feat_dir)
    missing_feats = [tid for tid in manifest["track_id"] if not (feat_dir / f"{tid}.npy").exists()]
    if missing_feats:
        raise FileNotFoundError(
            f"[{name}] {len(missing_feats)} feature files missing, e.g. {missing_feats[:5]}"
        )
    sample = np.load(feat_dir / f"{manifest['track_id'].iloc[0]}.npy")
    if sample.shape != (dim,) or sample.dtype != np.float32:
        raise ValueError(f"[{name}] feature shape/dtype {sample.shape}/{sample.dtype}")

    report = {
        "variant": name,
        "n_manifest": int(len(manifest)),
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "n_covered": len(union),
        "n_excluded": int(len(ids - union)),
        "feature_files": int(
            sum((feat_dir / f"{tid}.npy").exists() for tid in manifest["track_id"])
        ),
        "status": "ok",
    }
    return report
