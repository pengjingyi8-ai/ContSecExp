"""Formal baseline: frozen-split MERT mean + logistic regression.

Usage:
    python -m src.baseline --config configs/config.yaml
    python -m src.baseline --config configs/config.yaml --skip-clean
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import load_features, load_manifest, load_split_dir, mask_for_ids
from .metrics import (
    eer,
    group_bootstrap,
    metrics_at_threshold,
    paired_group_bootstrap_delta_eer,
    subset_mask,
)
from .validation import validate_dataset

RESULT_COLUMNS = ["experiment", "seed", "split", "condition", "eer", "f1", "auc"]
DETAIL_COLUMNS = [
    "experiment", "condition", "subset", "n", "n_real", "n_fake", "threshold",
    "false_pos", "false_neg",
    "eer", "eer_ci_low", "eer_ci_high",
    "f1", "f1_ci_low", "f1_ci_high",
    "auc", "auc_ci_low", "auc_ci_high",
    "delta_eer", "delta_eer_ci_low", "delta_eer_ci_high",
]


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_root(cfg: dict, cli_root: str | None) -> Path:
    root = cli_root or os.environ.get("SONICS_ROOT") or cfg["data"]["root"]
    return Path(root).expanduser().resolve()


def split_hashes(split_dir: Path) -> dict[str, str]:
    path = split_dir / "split_sha256.txt"
    hashes: dict[str, str] = {}
    if not path.exists():
        return hashes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            hashes[parts[1]] = parts[0]
    return hashes


def fit_lr(X_train: np.ndarray, y_train: np.ndarray, cfg: dict) -> dict:
    clf_cfg = cfg["classifier"]
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(
        C=float(clf_cfg["C"]),
        max_iter=int(clf_cfg["max_iter"]),
        class_weight=clf_cfg.get("class_weight"),
        solver=str(clf_cfg.get("solver", "lbfgs")),
        random_state=int(clf_cfg.get("random_state", 42)),
    )
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        clf.fit(scaler.transform(X_train), y_train)
    for rec in records:
        caught.append(f"{rec.category.__name__}: {rec.message}")
    n_iter = int(clf.n_iter_[0]) if hasattr(clf, "n_iter_") else -1
    if n_iter >= int(clf_cfg["max_iter"]):
        caught.append(
            f"did not converge: n_iter={n_iter} >= max_iter={clf_cfg['max_iter']}"
        )
    return {"scaler": scaler, "clf": clf, "n_iter": n_iter, "warnings": caught}


def score_for(model: dict, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return model["clf"].decision_function(model["scaler"].transform(X[mask]))


def write_scores(
    path: Path,
    manifest: pd.DataFrame,
    masks: list[np.ndarray],
    scores: list[np.ndarray],
) -> None:
    frames = []
    for mask, s in zip(masks, scores):
        frames.append(
            pd.DataFrame(
                {"track_id": manifest.loc[mask, "track_id"].to_numpy(), "score": s}
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(path, index=False, float_format="%.6f")


def evaluate_subset(
    *,
    experiment: str,
    condition: str,
    subset: str,
    mask: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    source: np.ndarray,
    label: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    boot_cfg: dict,
    delta: tuple[float, float, float] | None = None,
) -> tuple[dict, dict]:
    mask = mask & subset_mask(y, source, label, subset)
    if len(np.unique(y[mask])) < 2:
        raise ValueError(f"[{condition}/{subset}] subset is single-class")
    m = metrics_at_threshold(y[mask], scores[mask], threshold)
    ci = group_bootstrap(
        y[mask],
        scores[mask],
        groups[mask],
        threshold,
        n_resamples=int(boot_cfg["n_resamples"]),
        seed=int(boot_cfg["seed"]),
        ci=float(boot_cfg["ci"]),
    )
    detail = {
        "experiment": experiment,
        "condition": condition,
        "subset": subset,
        "n": m["n"],
        "n_real": m["n_real"],
        "n_fake": m["n_fake"],
        "threshold": m["threshold"],
        "false_pos": m["false_pos"],
        "false_neg": m["false_neg"],
        "eer": m["eer"],
        "eer_ci_low": ci["eer_ci"][0],
        "eer_ci_high": ci["eer_ci"][1],
        "f1": m["f1"],
        "f1_ci_low": ci["f1_ci"][0],
        "f1_ci_high": ci["f1_ci"][1],
        "auc": m["auc"],
        "auc_ci_low": ci["auc_ci"][0],
        "auc_ci_high": ci["auc_ci"][1],
        "delta_eer": np.nan,
        "delta_eer_ci_low": np.nan,
        "delta_eer_ci_high": np.nan,
    }
    if delta is not None:
        detail["delta_eer"] = delta[0]
        detail["delta_eer_ci_low"] = delta[1]
        detail["delta_eer_ci_high"] = delta[2]
    result = {
        "experiment": experiment,
        "seed": int(boot_cfg["seed"]),
        "split": "test",
        "condition": condition,
        "eer": m["eer"],
        "f1": m["f1"],
        "auc": m["auc"],
    }
    return result, detail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--skip-clean", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(Path(args.config))
    root = resolve_root(cfg, args.data_root)
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / cfg["paths"]["results"]
    art_dir = repo_root / cfg["paths"]["artifacts"]
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    print(f"[data] root={root}")
    manifest = load_manifest(root, cfg["data"]["manifest"])
    y = (manifest["label"] == "fake").astype(int).to_numpy()
    label = manifest["label"].astype(str).to_numpy()
    source = manifest["source"].astype(str).to_numpy()
    groups = manifest["group"].astype(str).to_numpy()
    X = load_features(
        root / cfg["data"]["feat_dir"], manifest["track_id"], int(cfg["features"]["dim"])
    )
    print(f"[data] manifest={len(manifest)} features={X.shape}")

    boot_cfg = cfg["eval"]["bootstrap"]
    seed = int(cfg["classifier"]["random_state"])
    per_source = list(cfg["eval"].get("per_source", []))

    validation_reports: list[dict] = []
    result_rows: list[dict] = []
    detail_rows: list[dict] = []
    model_records: dict = {}

    # ---- main baseline on frozen splits ----
    full_dir = root / cfg["data"]["splits"]["full"]
    report = validate_dataset(
        manifest,
        full_dir,
        root / cfg["data"]["feat_dir"],
        int(cfg["features"]["dim"]),
        name="full",
        expected_rows=int(cfg["data"]["expected_rows"]),
        require_full_coverage=True,
        check_manifest_column=True,
    )
    validation_reports.append(report)
    print(f"[validate] full: {report}")

    full_splits = load_split_dir(full_dir)
    train_mask = mask_for_ids(manifest, full_splits["train"])
    val_mask = mask_for_ids(manifest, full_splits["val"])
    test_mask = mask_for_ids(manifest, full_splits["test"])

    full_model = fit_lr(X[train_mask], y[train_mask], cfg)
    model_records["full"] = {
        "n_iter": full_model["n_iter"],
        "warnings": full_model["warnings"],
    }
    all_mask = np.ones(len(manifest), dtype=bool)
    full_scores = score_for(full_model, X, all_mask)
    val_scores = full_scores[val_mask]
    val_eer, val_threshold = eer(y[val_mask], val_scores)
    test_scores = full_scores[test_mask]
    print(
        f"[full] val EER={val_eer:.6f} threshold={val_threshold:.6f} "
        f"n_iter={full_model['n_iter']}"
    )

    result, detail = evaluate_subset(
        experiment="baseline",
        condition="matched_64k",
        subset="all",
        mask=test_mask,
        y=y,
        groups=groups,
        source=source,
        label=label,
        scores=full_scores,
        threshold=val_threshold,
        boot_cfg=boot_cfg,
    )
    result_rows.append(result)
    detail_rows.append(detail)

    for src in per_source:
        _, sub_detail = evaluate_subset(
            experiment="baseline",
            condition="matched_64k",
            subset=f"real_vs_{src}",
            mask=test_mask,
            y=y,
            groups=groups,
            source=source,
            label=label,
            scores=full_scores,
            threshold=val_threshold,
            boot_cfg=boot_cfg,
        )
        detail_rows.append(sub_detail)

    write_scores(
        out_dir / f"scores_full_{seed}.csv",
        manifest,
        [val_mask, test_mask],
        [val_scores, test_scores],
    )
    joblib.dump(full_model, art_dir / "full.joblib")

    # ---- clean sensitivity ----
    if not args.skip_clean:
        for variant in cfg["clean_sensitivity"]["variants"]:
            split_dir = root / cfg["data"]["splits"][variant]
            report = validate_dataset(
                manifest,
                split_dir,
                root / cfg["data"]["feat_dir"],
                int(cfg["features"]["dim"]),
                name=variant,
                expected_rows=int(cfg["data"]["expected_rows"]),
                require_full_coverage=False,
                check_manifest_column=False,
            )
            validation_reports.append(report)
            print(f"[validate] {variant}: {report}")

            splits = load_split_dir(split_dir)
            tr = mask_for_ids(manifest, splits["train"])
            va = mask_for_ids(manifest, splits["val"])
            own_test = mask_for_ids(manifest, splits["test"])
            outside = own_test & ~test_mask
            if outside.any():
                raise ValueError(
                    f"[{variant}] {int(outside.sum())} own-test ids are outside frozen test"
                )

            model = fit_lr(X[tr], y[tr], cfg)
            model_records[variant] = {
                "n_iter": model["n_iter"],
                "warnings": model["warnings"],
            }
            variant_scores = score_for(model, X, all_mask)
            va_scores = variant_scores[va]
            va_eer, thr = eer(y[va], va_scores)
            frozen_scores = variant_scores[test_mask]
            print(
                f"[{variant}] val EER={va_eer:.6f} threshold={thr:.6f} "
                f"n_iter={model['n_iter']}"
            )

            # Scores file: variant val + frozen test (own test is a subset).
            write_scores(
                out_dir / f"scores_{variant}_{seed}.csv",
                manifest,
                [va, test_mask],
                [va_scores, frozen_scores],
            )
            joblib.dump(model, art_dir / f"{variant}.joblib")

            own_cond = f"{variant}_train__{variant}_test"
            frozen_cond = f"{variant}_train__frozen_test"

            # Paired DeltaEER (variant - full) on frozen test.
            delta = paired_group_bootstrap_delta_eer(
                y[test_mask],
                test_scores,
                frozen_scores,
                groups[test_mask],
                n_resamples=int(boot_cfg["n_resamples"]),
                seed=int(boot_cfg["seed"]),
                ci=float(boot_cfg["ci"]),
            )
            point = (
                metrics_at_threshold(y[test_mask], frozen_scores, thr)["eer"]
                - metrics_at_threshold(y[test_mask], test_scores, val_threshold)["eer"]
            )

            result, detail = evaluate_subset(
                experiment="clean_sensitivity",
                condition=frozen_cond,
                subset="all",
                mask=test_mask,
                y=y,
                groups=groups,
                source=source,
                label=label,
                scores=variant_scores,
                threshold=thr,
                boot_cfg=boot_cfg,
                delta=(point, delta["delta_ci"][0], delta["delta_ci"][1]),
            )
            result_rows.append(result)
            detail_rows.append(detail)

            for src in per_source:
                _, sub_detail = evaluate_subset(
                    experiment="clean_sensitivity",
                    condition=frozen_cond,
                    subset=f"real_vs_{src}",
                    mask=test_mask,
                    y=y,
                    groups=groups,
                    source=source,
                    label=label,
                    scores=variant_scores,
                    threshold=thr,
                    boot_cfg=boot_cfg,
                )
                detail_rows.append(sub_detail)

            result, detail = evaluate_subset(
                experiment="clean_sensitivity",
                condition=own_cond,
                subset="all",
                mask=own_test,
                y=y,
                groups=groups,
                source=source,
                label=label,
                scores=variant_scores,
                threshold=thr,
                boot_cfg=boot_cfg,
            )
            result_rows.append(result)
            detail_rows.append(detail)

            for src in per_source:
                _, sub_detail = evaluate_subset(
                    experiment="clean_sensitivity",
                    condition=own_cond,
                    subset=f"real_vs_{src}",
                    mask=own_test,
                    y=y,
                    groups=groups,
                    source=source,
                    label=label,
                    scores=variant_scores,
                    threshold=thr,
                    boot_cfg=boot_cfg,
                )
                detail_rows.append(sub_detail)

    # ---- write outputs ----
    results = pd.DataFrame(result_rows, columns=RESULT_COLUMNS)
    details = pd.DataFrame(detail_rows, columns=DETAIL_COLUMNS)
    results.to_csv(out_dir / "results.csv", index=False, float_format="%.6f")
    details.to_csv(out_dir / "details.csv", index=False, float_format="%.6f")

    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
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
        "splits": {
            "full": split_hashes(root / cfg["data"]["splits"]["full"]),
        },
        "validation": validation_reports,
        "models": model_records,
        "runtime_sec": round(time.time() - t0, 2),
    }
    if not args.skip_clean:
        for variant in cfg["clean_sensitivity"]["variants"]:
            metadata["splits"][variant] = split_hashes(
                root / cfg["data"]["splits"][variant]
            )
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n== results ==")
    print(results.to_string(index=False))
    print(f"\nwrote {out_dir} ({len(results)} result rows, {len(details)} detail rows)")
    print(f"runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
