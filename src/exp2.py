"""Experiment 2: leave-one-generator-out generalization.

Usage:
    python -m src.exp2 --config configs/exp2.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

from .baseline import fit_lr, resolve_root, score_for, split_hashes
from .data import load_features, load_manifest, load_split_dir, mask_for_ids
from .metrics import eer, group_bootstrap, metrics_at_threshold
from .validation import validate_dataset

RESULT_COLUMNS = ["experiment", "seed", "split", "condition", "eer", "f1", "auc"]
DETAIL_COLUMNS = [
    "experiment", "direction", "condition", "n", "n_real", "n_fake",
    "threshold", "val_band_low", "val_band_high",
    "false_pos", "false_neg",
    "eer", "eer_ci_low", "eer_ci_high",
    "f1", "f1_ci_low", "f1_ci_high",
    "auc", "auc_ci_low", "auc_ci_high",
    "real_min_margin", "fake_min_margin",
    "midpoint_threshold", "midpoint_false_pos", "midpoint_false_neg", "midpoint_f1",
    "delta_eer", "delta_eer_ci_low", "delta_eer_ci_high",
    "delta_f1", "delta_f1_ci_low", "delta_f1_ci_high",
    "delta_auc", "delta_auc_ci_low", "delta_auc_ci_high",
    "bootstrap_p", "holm_p",
]


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvalues[idx]))
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def group_map(groups: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for i, g in enumerate(groups):
        out.setdefault(str(g), []).append(i)
    return {k: np.asarray(v, dtype=int) for k, v in out.items()}


def bootstrap_delta(
    real_groups: np.ndarray,
    real_scores: np.ndarray,
    cross_groups: np.ndarray,
    cross_scores: np.ndarray,
    same_groups: np.ndarray,
    same_scores: np.ndarray,
    cross_thr: float,
    same_thr: float,
    *,
    n_resamples: int,
    seed: int,
    ci: float,
) -> dict:
    """Bootstrap DeltaEER = cross - same, sharing real groups."""
    rg = group_map(real_groups)
    cg = group_map(cross_groups)
    sg = group_map(same_groups)
    rng = np.random.default_rng(seed)
    deltas_eer: list[float] = []
    deltas_f1: list[float] = []
    deltas_auc: list[float] = []
    for _ in range(n_resamples):
        r_idx = np.concatenate(
            [rg[str(g)] for g in rng.choice(list(rg), size=len(rg), replace=True)]
        )
        c_idx = np.concatenate(
            [cg[str(g)] for g in rng.choice(list(cg), size=len(cg), replace=True)]
        )
        s_idx = np.concatenate(
            [sg[str(g)] for g in rng.choice(list(sg), size=len(sg), replace=True)]
        )
        y_c = np.r_[np.zeros(len(r_idx), dtype=int), np.ones(len(c_idx), dtype=int)]
        s_c = np.r_[real_scores[r_idx], cross_scores[c_idx]]
        y_s = np.r_[np.zeros(len(r_idx), dtype=int), np.ones(len(s_idx), dtype=int)]
        s_s = np.r_[real_scores[r_idx], same_scores[s_idx]]
        mc = metrics_at_threshold(y_c, s_c, cross_thr)
        ms = metrics_at_threshold(y_s, s_s, same_thr)
        deltas_eer.append(mc["eer"] - ms["eer"])
        deltas_f1.append(mc["f1"] - ms["f1"])
        deltas_auc.append(mc["auc"] - ms["auc"])

    def pct(values: list[float]) -> tuple[float, float]:
        lo = (1.0 - ci) / 2.0 * 100.0
        hi = lo + ci * 100.0
        a, b = np.percentile(np.asarray(values), [lo, hi])
        return float(a), float(b)

    arr = np.asarray(deltas_eer)
    p = 2.0 * min(float((arr <= 0).mean()), float((arr >= 0).mean()))
    return {
        "delta_eer_ci": pct(deltas_eer),
        "delta_f1_ci": pct(deltas_f1),
        "delta_auc_ci": pct(deltas_auc),
        "p": min(1.0, p),
    }


def build_direction(
    manifest: pd.DataFrame,
    main_splits: dict[str, list[str]],
    exp2: dict,
    direction: str,
) -> dict:
    train_src = "suno" if direction == "forward" else "udio"
    target_src = "udio" if direction == "forward" else "suno"
    main_test = set(main_splits["test"])
    main_val = set(main_splits["val"])

    def ids_for(mask: pd.Series) -> set[str]:
        return set(manifest.loc[mask, "track_id"])

    real_test = ids_for((manifest["label"] == "real") & manifest["track_id"].isin(main_test))
    real_val = ids_for((manifest["label"] == "real") & manifest["track_id"].isin(main_val))
    same_fake = ids_for(
        (manifest["label"] == "fake") & (manifest["source"] == train_src)
        & manifest["track_id"].isin(main_test)
    )
    cross_fake = ids_for(
        (manifest["label"] == "fake") & (manifest["source"] == target_src)
        & manifest["track_id"].isin(main_test)
    )
    val_fake = ids_for(
        (manifest["label"] == "fake") & (manifest["source"] == train_src)
        & manifest["track_id"].isin(main_val)
    )

    block = exp2.get(direction, {})
    train = {str(x) for x in block.get("train", [])}
    cross = {str(x) for x in block.get("test", [])}
    if not train or not cross:
        raise ValueError(f"exp2.{direction} missing train/test")
    same_test = real_test | same_fake
    val = real_val | val_fake

    checks = {
        "train_cross_disjoint": not (train & cross),
        "train_same_disjoint": not (train & same_test),
        "val_train_cross_same_disjoint": not (val & (train | cross | same_test)),
        "cross_equals_real_plus_target_fake": cross == (real_test | cross_fake),
        "same_equals_real_plus_train_fake": same_test == (real_test | same_fake),
        "val_equals_real_plus_train_fake": val == (real_val | val_fake),
        "cross_same_share_real": (cross & real_test) == real_test
        and (same_test & real_test) == real_test,
    }
    if not all(checks.values()):
        raise ValueError(f"[{direction}] split checks failed: {checks}")

    # Composition checks.
    train_df = manifest[manifest["track_id"].isin(train)]
    cross_df = manifest[manifest["track_id"].isin(cross)]
    same_df = manifest[manifest["track_id"].isin(same_test)]
    if set(train_df["label"]) != {"real", "fake"}:
        raise ValueError(f"[{direction}] train labels unexpected")
    if set(cross_df["label"]) != {"real", "fake"}:
        raise ValueError(f"[{direction}] cross labels unexpected")
    if set(same_df["label"]) != {"real", "fake"}:
        raise ValueError(f"[{direction}] same labels unexpected")
    if set(cross_df.loc[cross_df["label"] == "fake", "source"]) != {target_src}:
        raise ValueError(f"[{direction}] cross fake source unexpected")
    if set(same_df.loc[same_df["label"] == "fake", "source"]) != {train_src}:
        raise ValueError(f"[{direction}] same fake source unexpected")
    if set(train_df.loc[train_df["label"] == "fake", "source"]) != {train_src}:
        raise ValueError(f"[{direction}] train fake source unexpected")

    # Group / song leakage for both test conditions.
    for tag, test in [("cross", cross), ("same", same_test)]:
        for label in ("real", "fake"):
            tr_g = set(manifest.loc[
                manifest["track_id"].isin(train) & (manifest["label"] == label), "group"
            ])
            te_g = set(manifest.loc[
                manifest["track_id"].isin(test) & (manifest["label"] == label), "group"
            ])
            if tr_g & te_g:
                raise ValueError(f"[{direction}/{tag}] {label} group leak")
        tr_s = set(manifest.loc[manifest["track_id"].isin(train), "song_id"])
        te_s = set(manifest.loc[manifest["track_id"].isin(test), "song_id"])
        if tr_s & te_s:
            raise ValueError(f"[{direction}/{tag}] song_id leak")

    return {
        "direction": direction,
        "train_source": train_src,
        "target_source": target_src,
        "train": train,
        "cross": cross,
        "same": same_test,
        "val": val,
        "checks": checks,
        "counts": {
            "train": len(train), "val": len(val),
            "cross": len(cross), "same": len(same_test),
            "real_test": len(real_test),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp2.yaml")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    t0 = time.time()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = resolve_root(cfg, args.data_root)
    repo = Path(__file__).resolve().parents[1]
    out_dir = repo / cfg["paths"]["results"]
    art_dir = repo / cfg["paths"]["artifacts"]
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(root, cfg["data"]["manifest"])
    y = (manifest["label"] == "fake").astype(int).to_numpy()
    groups = manifest["group"].astype(str).to_numpy()
    X = load_features(
        root / cfg["data"]["feat_dir"], manifest["track_id"], int(cfg["features"]["dim"])
    )
    main_dir = root / cfg["data"]["splits"]
    main_splits = load_split_dir(main_dir)
    validation = validate_dataset(
        manifest, main_dir, root / cfg["data"]["feat_dir"],
        int(cfg["features"]["dim"]), name="full",
        expected_rows=int(cfg["data"]["expected_rows"]),
        require_full_coverage=True, check_manifest_column=True,
    )
    exp2_path = root / cfg["data"]["exp2_split"]
    exp2 = load_json(exp2_path)

    boot = cfg["eval"]["bootstrap"]
    seed = int(cfg["classifier"]["random_state"])
    all_mask = np.ones(len(manifest), dtype=bool)
    result_rows: list[dict] = []
    detail_rows: list[dict] = []
    details: dict[tuple[str, str], dict] = {}
    stats: dict[str, dict] = {}
    model_info: dict = {}
    direction_checks: dict = {}
    threshold_info: dict = {}

    for direction in cfg["eval"]["directions"]:
        spec = build_direction(manifest, main_splits, exp2, direction)
        direction_checks[direction] = {"checks": spec["checks"], "counts": spec["counts"]}
        print(f"[{direction}] counts={spec['counts']}")

        train_mask = mask_for_ids(manifest, spec["train"])
        val_mask = mask_for_ids(manifest, spec["val"])
        cross_mask = mask_for_ids(manifest, spec["cross"])
        same_mask = mask_for_ids(manifest, spec["same"])

        model = fit_lr(X[train_mask], y[train_mask], cfg)
        model_info[direction] = {
            "n_iter": model["n_iter"], "warnings": model["warnings"]
        }
        scores = score_for(model, X, all_mask)
        val_scores = scores[val_mask]
        val_eer, threshold = eer(y[val_mask], val_scores)
        band_low = float(val_scores[y[val_mask] == 0].max())
        band_high = float(val_scores[y[val_mask] == 1].min())
        midpoint = (band_low + band_high) / 2 if band_low < band_high else np.nan
        threshold_info[direction] = {
            "val_eer": val_eer, "threshold": threshold,
            "band_low": band_low, "band_high": band_high,
            "midpoint": midpoint, "val_n": int(val_mask.sum()),
        }
        print(
            f"[{direction}] val EER={val_eer:.6f} thr={threshold:.6f} "
            f"band=[{band_low:.6f},{band_high:.6f}] n_iter={model['n_iter']}"
        )

        for cond, mask in [("cross_source", cross_mask), ("same_source", same_mask)]:
            m = metrics_at_threshold(y[mask], scores[mask], threshold)
            ci = group_bootstrap(
                y[mask], scores[mask], groups[mask], threshold,
                n_resamples=int(boot["n_resamples"]), seed=int(boot["seed"]),
                ci=float(boot["ci"]),
            )
            real_scores = scores[mask][y[mask] == 0]
            fake_scores = scores[mask][y[mask] == 1]
            row = {
                "experiment": f"exp2_{direction}",
                "direction": direction,
                "condition": cond,
                "n": m["n"], "n_real": m["n_real"], "n_fake": m["n_fake"],
                "threshold": threshold,
                "val_band_low": band_low, "val_band_high": band_high,
                "false_pos": m["false_pos"], "false_neg": m["false_neg"],
                "eer": m["eer"], "eer_ci_low": ci["eer_ci"][0], "eer_ci_high": ci["eer_ci"][1],
                "f1": m["f1"], "f1_ci_low": ci["f1_ci"][0], "f1_ci_high": ci["f1_ci"][1],
                "auc": m["auc"], "auc_ci_low": ci["auc_ci"][0], "auc_ci_high": ci["auc_ci"][1],
                "real_min_margin": float((threshold - real_scores).min()),
                "fake_min_margin": float((fake_scores - threshold).min()),
                "midpoint_threshold": midpoint,
                "midpoint_false_pos": np.nan, "midpoint_false_neg": np.nan,
                "midpoint_f1": np.nan,
                "delta_eer": np.nan, "delta_eer_ci_low": np.nan, "delta_eer_ci_high": np.nan,
                "delta_f1": np.nan, "delta_f1_ci_low": np.nan, "delta_f1_ci_high": np.nan,
                "delta_auc": np.nan, "delta_auc_ci_low": np.nan, "delta_auc_ci_high": np.nan,
                "bootstrap_p": np.nan, "holm_p": np.nan,
            }
            if np.isfinite(midpoint):
                mm = metrics_at_threshold(y[mask], scores[mask], float(midpoint))
                row["midpoint_false_pos"] = mm["false_pos"]
                row["midpoint_false_neg"] = mm["false_neg"]
                row["midpoint_f1"] = mm["f1"]
            result_rows.append({
                "experiment": f"exp2_{direction}",
                "seed": seed, "split": "test", "condition": cond,
                "eer": m["eer"], "f1": m["f1"], "auc": m["auc"],
            })
            details[(direction, cond)] = row
            detail_rows.append(row)

        # Save scores for val and both test conditions.
        for tag, mask in [("val", val_mask), ("cross", cross_mask), ("same", same_mask)]:
            pd.DataFrame({
                "track_id": manifest.loc[mask, "track_id"].to_numpy(),
                "score": scores[mask],
            }).to_csv(
                out_dir / f"scores_exp2_{direction}_{tag}_{seed}.csv",
                index=False, float_format="%.6f",
            )
        joblib.dump(model, art_dir / f"{direction}.joblib")

        # Paired delta on shared real test.
        cross_idx = np.flatnonzero(cross_mask)
        same_idx = np.flatnonzero(same_mask)
        cross_real = cross_idx[y[cross_idx] == 0]
        same_real = same_idx[y[same_idx] == 0]
        if not np.array_equal(cross_real, same_real):
            raise ValueError(f"[{direction}] shared real test order mismatch")
        cross_fake = cross_idx[y[cross_idx] == 1]
        same_fake = same_idx[y[same_idx] == 1]
        stats[direction] = {
            "real_groups": groups[cross_real],
            "real_scores": scores[cross_real],
            "cross_groups": groups[cross_fake],
            "cross_scores": scores[cross_fake],
            "same_groups": groups[same_fake],
            "same_scores": scores[same_fake],
            "cross_thr": threshold,
            "same_thr": threshold,
        }

    # Delta bootstrap + Holm across the two directions.
    pvals: list[float] = []
    for direction in cfg["eval"]["directions"]:
        s = stats[direction]
        d = bootstrap_delta(
            s["real_groups"], s["real_scores"],
            s["cross_groups"], s["cross_scores"],
            s["same_groups"], s["same_scores"],
            s["cross_thr"], s["same_thr"],
            n_resamples=int(boot["n_resamples"]), seed=int(boot["seed"]),
            ci=float(boot["ci"]),
        )
        cross_row = details[(direction, "cross_source")]
        same_row = details[(direction, "same_source")]
        cross_row["delta_eer"] = cross_row["eer"] - same_row["eer"]
        cross_row["delta_f1"] = cross_row["f1"] - same_row["f1"]
        cross_row["delta_auc"] = cross_row["auc"] - same_row["auc"]
        cross_row["delta_eer_ci_low"], cross_row["delta_eer_ci_high"] = d["delta_eer_ci"]
        cross_row["delta_f1_ci_low"], cross_row["delta_f1_ci_high"] = d["delta_f1_ci"]
        cross_row["delta_auc_ci_low"], cross_row["delta_auc_ci_high"] = d["delta_auc_ci"]
        cross_row["bootstrap_p"] = d["p"]
        pvals.append(d["p"])
    adjusted = holm(pvals)
    for direction, p_adj in zip(cfg["eval"]["directions"], adjusted):
        details[(direction, "cross_source")]["holm_p"] = p_adj

    results = pd.DataFrame(result_rows, columns=RESULT_COLUMNS)
    detail_df = pd.DataFrame(detail_rows, columns=DETAIL_COLUMNS)
    results.to_csv(out_dir / "results.csv", index=False, float_format="%.6f")
    detail_df.to_csv(out_dir / "details.csv", index=False, float_format="%.6f")

    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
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
        },
        "git_commit": commit,
        "split_hashes": split_hashes(main_dir),
        "exp2_json_sha256": sha256(exp2_path),
        "validation": validation,
        "direction_checks": direction_checks,
        "models": model_info,
        "thresholds": threshold_info,
        "runtime_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n== results ==")
    print(results.to_string(index=False))
    print("\n== delta EER ==")
    print(detail_df.loc[
        detail_df["condition"] == "cross_source",
        ["direction", "delta_eer", "delta_eer_ci_low", "delta_eer_ci_high",
         "bootstrap_p", "holm_p"],
    ].to_string(index=False))
    print(f"\nwrote {out_dir}")
    print(f"runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
