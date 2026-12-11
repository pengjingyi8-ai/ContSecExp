"""Supplementary analyses for experiment 2.

Reads existing scores only: no model training, no re-splitting.

Usage:
    python -m src.exp2_analysis --config configs/exp2.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .baseline import resolve_root
from .data import load_manifest
from .exp2 import bootstrap_delta, group_map
from .metrics import eer


def load_scores(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"track_id": str})
    if df["track_id"].duplicated().any():
        raise ValueError(f"duplicate track_id in {path}")
    return df


def with_labels(manifest: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    d = manifest[["track_id", "label", "source", "group"]].merge(
        scores, on="track_id", how="inner"
    )
    d["y"] = (d["label"] == "fake").astype(int)
    return d


def classification_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = (s >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    balanced = (recall + specificity) / 2.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "n": int(len(y)), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "recall": float(recall), "specificity": float(specificity),
        "balanced_accuracy": float(balanced), "precision": float(precision),
        "threshold": float(thr),
    }


def bootstrap_classification(
    y: np.ndarray, s: np.ndarray, groups: np.ndarray, thr: float,
    n_resamples: int, seed: int, ci: float,
) -> dict:
    maps = {cls: group_map(groups[y == cls]) for cls in (0, 1)}
    idx_by_class = {cls: np.flatnonzero(y == cls) for cls in (0, 1)}
    rng = np.random.default_rng(seed)
    rec, spec, bal = [], [], []
    for _ in range(n_resamples):
        parts = []
        for cls in (0, 1):
            names = list(maps[cls])
            chosen = rng.choice(names, size=len(names), replace=True)
            parts.append(np.concatenate([idx_by_class[cls][maps[cls][str(g)]] for g in chosen]))
        idx = np.concatenate(parts)
        m = classification_metrics(y[idx], s[idx], thr)
        rec.append(m["recall"]); spec.append(m["specificity"]); bal.append(m["balanced_accuracy"])

    def pct(vals):
        lo = (1 - ci) / 2 * 100
        hi = lo + ci * 100
        a, b = np.percentile(np.asarray(vals), [lo, hi])
        return float(a), float(b)

    return {
        "recall_ci": pct(rec), "specificity_ci": pct(spec), "balanced_accuracy_ci": pct(bal),
    }


def delta_eer(y_c, s_c, y_s, s_s) -> float:
    return float(eer(y_c, s_c)[0] - eer(y_s, s_s)[0])


def bootstrap_delta_variant(
    real_groups, real_scores, cross_groups, cross_scores,
    same_groups, same_scores, n_resamples, seed, ci, mode,
) -> dict:
    rng = np.random.default_rng(seed)
    rg = group_map(real_groups)
    cg = group_map(cross_groups)
    sg = group_map(same_groups)
    vals = []
    for _ in range(n_resamples):
        if mode == "shared_group":
            r_idx = np.concatenate([rg[str(g)] for g in rng.choice(list(rg), len(rg), replace=True)])
            c_idx = np.concatenate([cg[str(g)] for g in rng.choice(list(cg), len(cg), replace=True)])
            s_idx = np.concatenate([sg[str(g)] for g in rng.choice(list(sg), len(sg), replace=True)])
            r1 = r2 = r_idx
        elif mode == "independent_group":
            r1_idx = np.concatenate([rg[str(g)] for g in rng.choice(list(rg), len(rg), replace=True)])
            r2_idx = np.concatenate([rg[str(g)] for g in rng.choice(list(rg), len(rg), replace=True)])
            c_idx = np.concatenate([cg[str(g)] for g in rng.choice(list(cg), len(cg), replace=True)])
            s_idx = np.concatenate([sg[str(g)] for g in rng.choice(list(sg), len(sg), replace=True)])
            r1, r2 = r1_idx, r2_idx
        elif mode == "sample":
            r1_idx = rng.integers(0, len(real_scores), len(real_scores))
            c_idx = rng.integers(0, len(cross_scores), len(cross_scores))
            s_idx = rng.integers(0, len(same_scores), len(same_scores))
            r1 = r2 = r1_idx
        else:
            raise ValueError(mode)
        y_c = np.r_[np.zeros(len(r1), int), np.ones(len(c_idx), int)]
        s_c = np.r_[real_scores[r1], cross_scores[c_idx]]
        y_s = np.r_[np.zeros(len(r2), int), np.ones(len(s_idx), int)]
        s_s = np.r_[real_scores[r2], same_scores[s_idx]]
        vals.append(delta_eer(y_c, s_c, y_s, s_s))
    arr = np.asarray(vals)
    lo = (1 - ci) / 2 * 100
    hi = lo + ci * 100
    return {
        "delta_eer_ci": [float(x) for x in np.percentile(arr, [lo, hi])],
        "mean": float(arr.mean()),
        "p_approx": float(min(1.0, 2 * min((arr <= 0).mean(), (arr >= 0).mean()))),
        "n_resamples": int(n_resamples),
    }


def group_stats(d: pd.DataFrame) -> dict:
    real = d[d["y"] == 0]
    fake = d[d["y"] == 1]
    return {
        "real_samples": int(len(real)),
        "real_unique_groups": int(real["group"].nunique()),
        "real_max_group_size": int(real.groupby("group").size().max()),
        "fake_samples": int(len(fake)),
        "fake_unique_groups": int(fake["group"].nunique()),
        "fake_groups_gt1": int((fake.groupby("group").size() > 1).sum()),
        "fake_max_group_size": int(fake.groupby("group").size().max()),
    }


def make_plot(
    forward: dict[str, pd.DataFrame],
    thresholds: dict[str, float],
    eer_threshold: float,
    fixed_metrics: dict,
    out_path: Path,
) -> None:
    panels = [
        ("val", "Val (seen: Suno)"),
        ("same", "Same-source test (Suno)"),
        ("cross", "Cross-source test (Udio)"),
    ]
    all_scores = np.concatenate([d["score"].to_numpy() for d in forward.values()])
    bins = np.linspace(float(all_scores.min()) - 1.0, float(all_scores.max()) + 1.0, 56)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True, sharey=True)
    for ax, (tag, title) in zip(axes, panels):
        d = forward[tag]
        real = d.loc[d["y"] == 0, "score"]
        fake = d.loc[d["y"] == 1, "score"]
        ax.hist(real, bins=bins, density=True, alpha=0.55, color="#1f77b4", label="real")
        ax.hist(fake, bins=bins, density=True, alpha=0.55, color="#ff7f0e", label="fake")
        ax.axvline(thresholds["fixed"], color="crimson", lw=1.8,
                   label=f"val threshold {thresholds['fixed']:.6f}")
        ax.axvline(thresholds["midpoint"], color="green", lw=1.4, ls="--",
                   label=f"band midpoint {thresholds['midpoint']:.6f}")
        ax.set_title(title)
        ax.set_xlabel("Decision score")
        ax.grid(alpha=0.2)
    # EER-optimal line only on the cross panel (explanatory).
    axes[2].axvline(eer_threshold, color="gray", lw=1.2, ls=":",
                    label=f"EER-optimal (test) {eer_threshold:.6f}")
    fn = int(fixed_metrics["FN"])
    n_fake = int(fixed_metrics["TP"]) + fn
    axes[2].text(
        0.03, 0.95,
        f"FN={fn}/{n_fake} = {fn / n_fake:.1%} of Udio fake samples\n"
        "fall below the fixed threshold",
        transform=axes[2].transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.8),
    )
    axes[0].set_ylabel("Density")
    handles, labels = axes[0].get_legend_handles_labels()
    for h, lab in zip(*axes[2].get_legend_handles_labels()):
        if lab.startswith("EER-optimal"):
            handles.append(h)
            labels.append(lab)
    fig.legend(
        handles, labels, loc="lower center", ncol=5, fontsize=8,
        frameon=False, bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("Forward score distributions: fixed threshold vs shifted fake scores", y=1.02)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp2.yaml")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = resolve_root(cfg, args.data_root)
    repo = Path(__file__).resolve().parents[1]
    res_dir = repo / cfg["paths"]["results"]
    manifest = load_manifest(root, cfg["data"]["manifest"])
    details = pd.read_csv(res_dir / "details.csv")
    boot = cfg["eval"]["bootstrap"]
    seed = int(cfg["classifier"]["random_state"])

    data: dict[str, dict[str, pd.DataFrame]] = {}
    metrics_rows: list[dict] = []
    for direction in cfg["eval"]["directions"]:
        data[direction] = {}
        for tag in ("val", "same", "cross"):
            scores = load_scores(res_dir / f"scores_exp2_{direction}_{tag}_{seed}.csv")
            data[direction][tag] = with_labels(manifest, scores)
        for tag, cond in (("cross", "cross_source"), ("same", "same_source")):
            d = data[direction][tag]
            y = d["y"].to_numpy(); s = d["score"].to_numpy(); g = d["group"].astype(str).to_numpy()
            row = details[(details["direction"] == direction) & (details["condition"] == cond)].iloc[0]
            _, eer_thr = eer(y, s)
            thresholds = [
                ("val_eer", float(row["threshold"]), "fixed decision rule"),
                ("val_band_midpoint", float(row["midpoint_threshold"]), "supplementary; val-only"),
                ("eer_optimal_test", float(eer_thr), "explanatory only; not used for selection"),
            ]
            for thr_type, thr, note in thresholds:
                if not np.isfinite(thr):
                    continue
                m = classification_metrics(y, s, thr)
                ci = bootstrap_classification(
                    y, s, g, thr,
                    n_resamples=int(boot["n_resamples"]), seed=int(boot["seed"]),
                    ci=float(boot["ci"]),
                )
                metrics_rows.append({
                    "experiment": f"exp2_{direction}",
                    "direction": direction,
                    "condition": cond,
                    "threshold_type": thr_type,
                    "threshold": thr,
                    "n": m["n"], "TP": m["TP"], "FP": m["FP"],
                    "FN": m["FN"], "TN": m["TN"],
                    "recall": m["recall"],
                    "recall_ci_low": ci["recall_ci"][0], "recall_ci_high": ci["recall_ci"][1],
                    "specificity": m["specificity"],
                    "specificity_ci_low": ci["specificity_ci"][0],
                    "specificity_ci_high": ci["specificity_ci"][1],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "ba_ci_low": ci["balanced_accuracy_ci"][0],
                    "ba_ci_high": ci["balanced_accuracy_ci"][1],
                    "precision": m["precision"],
                    "note": note,
                })
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(res_dir / "metrics_extended.csv", index=False, float_format="%.6f")

    # Bootstrap audit.
    audit: dict = {"conditions": {}, "seed_stability": {}, "strategy_comparison": {},
                   "checks": {}, "notes": []}
    for direction in cfg["eval"]["directions"]:
        cross = data[direction]["cross"]; same = data[direction]["same"]
        real_c = cross[cross["y"] == 0]; real_s = same[same["y"] == 0]
        if not np.array_equal(real_c["score"].to_numpy(), real_s["score"].to_numpy()):
            raise ValueError(f"[{direction}] shared real scores differ")
        cf = cross[cross["y"] == 1]; sf = same[same["y"] == 1]
        audit["conditions"][f"{direction}_cross"] = group_stats(cross)
        audit["conditions"][f"{direction}_same"] = group_stats(same)
        audit["seed_stability"][direction] = []
        for sd in (seed, seed + 1, seed + 2):
            d = bootstrap_delta(
                real_c["group"].astype(str).to_numpy(), real_c["score"].to_numpy(),
                cf["group"].astype(str).to_numpy(), cf["score"].to_numpy(),
                sf["group"].astype(str).to_numpy(), sf["score"].to_numpy(),
                float(details.loc[(details.direction == direction) & (details.condition == "cross_source"), "threshold"].iloc[0]),
                float(details.loc[(details.direction == direction) & (details.condition == "same_source"), "threshold"].iloc[0]),
                n_resamples=int(boot["n_resamples"]), seed=sd, ci=float(boot["ci"]),
            )
            audit["seed_stability"][direction].append({
                "seed": sd,
                "delta_eer_ci": [d["delta_eer_ci"][0], d["delta_eer_ci"][1]],
                "delta_f1_ci": [d["delta_f1_ci"][0], d["delta_f1_ci"][1]],
                "delta_auc_ci": [d["delta_auc_ci"][0], d["delta_auc_ci"][1]],
                "p_approx": d["p"],
            })
        audit["strategy_comparison"][direction] = {}
        for mode in ("shared_group", "independent_group", "sample"):
            audit["strategy_comparison"][direction][mode] = bootstrap_delta_variant(
                real_c["group"].astype(str).to_numpy(), real_c["score"].to_numpy(),
                cf["group"].astype(str).to_numpy(), cf["score"].to_numpy(),
                sf["group"].astype(str).to_numpy(), sf["score"].to_numpy(),
                n_resamples=int(boot["n_resamples"]), seed=int(boot["seed"]),
                ci=float(boot["ci"]), mode=mode,
            )
        audit["checks"][f"{direction}_shared_real_scores_identical"] = True

    audit["checks"]["fixed_threshold_not_reselected"] = True
    audit["checks"]["no_training_no_resplit"] = True
    audit["notes"] = [
        "Resampling unit: real by artist, fake by id.",
        "Delta bootstrap shares real resamples; cross/same fake groups resampled independently.",
        "Threshold fixed at the val-EER threshold; not reselected inside bootstrap.",
        "95% CI is a percentile bootstrap interval over 1000 group resamples.",
        "bootstrap_p is an approximate sign bootstrap p = 2*min(P(delta<=0), P(delta>=0)), not an exact test; use CI as primary.",
        "Seeds 42/43/44 are bootstrap resampling seeds, not model-training seeds; the model is trained once.",
        "Group and sample-level variants are reported for sensitivity.",
    ]
    (res_dir / "bootstrap_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Consistency audit: results <-> details <-> extended metrics.
    results = pd.read_csv(res_dir / "results.csv")
    checks = {
        "results_vs_details": True,
        "metrics_formulas": True,
        "val_metrics_vs_details": True,
        "metrics_counts_add_up": True,
    }
    for _, r in results.iterrows():
        direction = str(r["experiment"]).replace("exp2_", "")
        d = details[(details["direction"] == direction) & (details["condition"] == r["condition"])].iloc[0]
        for key in ("eer", "f1", "auc"):
            if abs(float(r[key]) - float(d[key])) > 1e-6:
                checks["results_vs_details"] = False
    for _, m in metrics.iterrows():
        recall = m["TP"] / (m["TP"] + m["FN"])
        specificity = m["TN"] / (m["TN"] + m["FP"])
        balanced = (recall + specificity) / 2
        if abs(recall - m["recall"]) > 1e-9 or abs(specificity - m["specificity"]) > 1e-9 \
                or abs(balanced - m["balanced_accuracy"]) > 1e-9:
            checks["metrics_formulas"] = False
        if int(m["TP"] + m["FP"] + m["FN"] + m["TN"]) != int(m["n"]):
            checks["metrics_counts_add_up"] = False
        if m["threshold_type"] == "val_eer":
            d = details[(details["direction"] == m["direction"]) & (details["condition"] == m["condition"])].iloc[0]
            if abs(float(m["threshold"]) - float(d["threshold"])) > 1e-9 \
                    or int(m["FP"]) != int(d["false_pos"]) or int(m["FN"]) != int(d["false_neg"]):
                checks["val_metrics_vs_details"] = False

    fwd_metrics = metrics[(metrics["direction"] == "forward")
                          & (metrics["condition"] == "cross_source")].set_index("threshold_type")
    fixed_row = fwd_metrics.loc["val_eer"]
    mid_row = fwd_metrics.loc["val_band_midpoint"]
    eer_row = fwd_metrics.loc["eer_optimal_test"]
    fwd_detail = details[(details["direction"] == "forward")
                         & (details["condition"] == "cross_source")].iloc[0]
    checks["figure_threshold_matches_details"] = (
        abs(float(fixed_row["threshold"]) - float(fwd_detail["threshold"])) <= 1e-9
    )
    checks["figure_fn_matches_details"] = int(fixed_row["FN"]) == int(fwd_detail["false_neg"])
    checks["figure_fn_denominator_is_fake"] = int(fixed_row["TP"] + fixed_row["FN"]) == int(fwd_detail["n_fake"])

    audit = {
        "checks": {k: bool(v) for k, v in checks.items()},
        "figure_values": {
            "fixed_threshold": float(fixed_row["threshold"]),
            "midpoint_threshold": float(mid_row["threshold"]),
            "eer_optimal_test_threshold": float(eer_row["threshold"]),
            "TP": int(fixed_row["TP"]), "FN": int(fixed_row["FN"]),
            "n_fake": int(fixed_row["TP"] + fixed_row["FN"]),
            "fn_share_of_fakes": float(fixed_row["FN"] / (fixed_row["TP"] + fixed_row["FN"])),
            "caption": (
                f"{int(fixed_row['FN'])}/{int(fixed_row['TP'] + fixed_row['FN'])} = "
                f"{fixed_row['FN'] / (fixed_row['TP'] + fixed_row['FN']):.1%} "
                "of Udio fake samples fall below the fixed threshold."
            ),
        },
        "class_definition": {
            "positive": "fake", "negative": "real",
            "recall": "TP/(TP+FN) = fake detection rate",
            "specificity": "TN/(TN+FP) = real rejection rate",
            "balanced_accuracy": "(recall + specificity)/2",
        },
    }
    (res_dir / "consistency_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not all(audit["checks"].values()):
        raise ValueError(f"consistency checks failed: {audit['checks']}")

    # Forward score distribution plot (values sourced from metrics_extended.csv).
    fwd = data["forward"]
    thresholds = {
        "fixed": float(fixed_row["threshold"]),
        "midpoint": float(mid_row["threshold"]),
    }
    fixed_metrics = {"TP": int(fixed_row["TP"]), "FN": int(fixed_row["FN"])}
    make_plot(
        fwd, thresholds, float(eer_row["threshold"]), fixed_metrics,
        res_dir / "figures" / "forward_score_distribution.png",
    )

    print("wrote:")
    print(" ", res_dir / "metrics_extended.csv")
    print(" ", res_dir / "bootstrap_audit.json")
    print(" ", res_dir / "consistency_audit.json")
    print(" ", res_dir / "figures" / "forward_score_distribution.png")
    print("\n== extended metrics (all conditions) ==")
    print(metrics[[
        "direction", "condition", "threshold_type", "threshold", "TP", "FP", "FN", "TN",
        "recall", "specificity", "balanced_accuracy",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
