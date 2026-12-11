"""Independent verification of the formal baseline artifacts.

Recomputes metrics, checks score files, threshold bands, clean-sensitivity
diagnostics, C sensitivity and whether the old sanity split equals the frozen
split. Writes results/baseline/verification.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from .baseline import load_config, resolve_root
from .data import load_features, load_manifest, load_split_dir, mask_for_ids
from .metrics import eer


def indep_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "eer": float((fpr[i] + fnr[i]) / 2),
        "auc": float(roc_auc_score(y, s)),
        "f1": float(f1),
        "false_pos": int(fp),
        "false_neg": int(fn),
        "threshold": float(thr),
        "n": int(len(y)),
    }


def load_scores(path: Path) -> dict[str, float]:
    df = pd.read_csv(path, dtype={"track_id": str})
    if df["track_id"].duplicated().any():
        raise ValueError(f"duplicate track_id in {path}")
    return dict(zip(df["track_id"], df["score"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    root = resolve_root(cfg, args.data_root)
    repo = Path(__file__).resolve().parents[1]
    res_dir = repo / cfg["paths"]["results"]
    out: dict = {"checks": {}, "metrics": [], "threshold_bands": {},
                 "clean_diagnostics": {}, "c_sensitivity": []}

    manifest = load_manifest(root, cfg["data"]["manifest"])
    y = (manifest["label"] == "fake").astype(int).to_numpy()
    feat_dir = root / cfg["data"]["feat_dir"]
    X = load_features(feat_dir, manifest["track_id"], int(cfg["features"]["dim"]))

    # Feature integrity over all 6000 files.
    nonfinite = allzero = 0
    seen: set[bytes] = set()
    dup = 0
    for tid in manifest["track_id"]:
        x = np.load(feat_dir / f"{tid}.npy")
        if not np.isfinite(x).all():
            nonfinite += 1
        if not np.any(x):
            allzero += 1
        h = x.tobytes()
        if h in seen:
            dup += 1
        seen.add(h)
    out["feature_integrity"] = {
        "n": len(manifest), "nonfinite": nonfinite, "allzero": allzero,
        "duplicate_vectors": dup,
    }
    out["checks"]["features_ok"] = nonfinite == 0 and allzero == 0 and dup == 0

    # Score-file coverage and metrics recomputation.
    full_ids = set(load_split_dir(root / cfg["data"]["splits"]["full"])["test"])
    variants = {
        "full": ("full", full_ids),
        "clean": ("clean", full_ids),
        "clean_cons": ("clean_cons", full_ids),
    }
    scores = {v: load_scores(res_dir / f"scores_{v}_42.csv") for v in variants}
    out["splits_extra"] = {}
    for v, (_, ids) in variants.items():
        got = set(scores[v])
        split_dir = root / cfg["data"]["splits"]["clean" if v == "clean" else
                                          "clean_cons" if v == "clean_cons" else "full"]
        variant_ids = set(load_split_dir(split_dir)["test"])
        # Files store variant val + frozen test, so own test is a subset.
        need = set(load_split_dir(split_dir)["val"]) | (full_ids if v != "full" else variant_ids)
        out["splits_extra"][v] = {
            "score_rows": len(got), "expected_rows": len(need),
            "missing": len(need - got), "extra": len(got - need),
        }
    out["checks"]["score_files_ok"] = all(
        x["missing"] == 0 and x["extra"] == 0 for x in out["splits_extra"].values()
    )

    details = pd.read_csv(res_dir / "details.csv")
    results = pd.read_csv(res_dir / "results.csv")
    all_details = details[details["subset"] == "all"].set_index("condition")
    test_mask = mask_for_ids(manifest, list(full_ids))
    cond_map = {
        "matched_64k": ("full", full_ids),
        "clean_train__frozen_test": ("clean", full_ids),
        "clean_train__clean_test": ("clean", set(load_split_dir(root / cfg["data"]["splits"]["clean"])["test"])),
        "clean_cons_train__frozen_test": ("clean_cons", full_ids),
        "clean_cons_train__clean_cons_test": ("clean_cons", set(load_split_dir(root / cfg["data"]["splits"]["clean_cons"])["test"])),
    }
    metrics_match = True
    for cond, (variant, ids) in cond_map.items():
        row = all_details.loc[cond]
        mask = manifest["track_id"].isin(ids).to_numpy()
        s = np.array([scores[variant][t] for t in manifest.loc[mask, "track_id"]])
        got = indep_metrics(y[mask], s, float(row["threshold"]))
        for key in ["eer", "f1", "auc", "false_pos", "false_neg", "n"]:
            if abs(float(got[key]) - float(row[key])) > 1e-6:
                metrics_match = False
        out["metrics"].append({"condition": cond, **got,
                               "reported_eer": float(row["eer"]),
                               "reported_f1": float(row["f1"])})
    out["checks"]["metrics_match"] = metrics_match

    # Threshold band (val) and alternative threshold on test.
    for variant in ["full", "clean", "clean_cons"]:
        split_dir = root / cfg["data"]["splits"][
            "full" if variant == "full" else "clean" if variant == "clean" else "clean_cons"]
        val_ids = set(load_split_dir(split_dir)["val"])
        vmask = manifest["track_id"].isin(val_ids).to_numpy()
        vs = np.array([scores[variant][t] for t in manifest.loc[vmask, "track_id"]])
        vy = y[vmask]
        max_real = float(vs[vy == 0].max())
        min_fake = float(vs[vy == 1].min())
        band = {"max_real_val": max_real, "min_fake_val": min_fake,
                "perfect_separation": max_real < min_fake}
        cond = "matched_64k" if variant == "full" else (
            "clean_train__frozen_test" if variant == "clean" else
            "clean_cons_train__frozen_test")
        thr = float(all_details.loc[cond, "threshold"])
        band["reported_threshold"] = thr
        tm = manifest["track_id"].isin(full_ids).to_numpy()
        ts = np.array([scores[variant][t] for t in manifest.loc[tm, "track_id"]])
        ty = y[tm]
        band["test_min_fake"] = float(ts[ty == 1].min())
        for name, t in [("reported", thr), ("midpoint", (max_real + min_fake) / 2)]:
            m = indep_metrics(ty, ts, t)
            band[name] = {"threshold": t, "false_pos": m["false_pos"],
                          "false_neg": m["false_neg"], "f1": m["f1"]}
        out["threshold_bands"][variant] = band

    # Clean-sensitivity diagnostics against full.
    f_scores = np.array([scores["full"][t] for t in manifest.loc[test_mask, "track_id"]])
    f_thr = float(all_details.loc["matched_64k", "threshold"])
    for variant in ["clean", "clean_cons"]:
        v_scores = np.array([scores[variant][t] for t in manifest.loc[test_mask, "track_id"]])
        cond = "clean_train__frozen_test" if variant == "clean" else "clean_cons_train__frozen_test"
        v_thr = float(all_details.loc[cond, "threshold"])
        pf = (f_scores >= f_thr).astype(int)
        pv = (v_scores >= v_thr).astype(int)
        out["clean_diagnostics"][variant] = {
            "prediction_disagreement": int((pf != pv).sum()),
            "pearson": float(pearsonr(f_scores, v_scores)[0]),
            "spearman": float(spearmanr(f_scores, v_scores)[0]),
            "mean_abs_score_diff": float(np.abs(v_scores - f_scores).mean()),
            "max_abs_score_diff": float(np.abs(v_scores - f_scores).max()),
        }

    # Old sanity split reproduction (train_mert_lr.py logic, seed=42).
    fake = pd.read_csv(root / "manifests/fake_selected.csv", low_memory=False)[["track_id", "id"]]
    d = manifest.merge(fake, on="track_id", how="left")
    d["old_group"] = np.where(d["label"] == "real",
                              d["artist"].fillna("unknown_artist").astype(str),
                              d["id"].astype(str))

    def split_groups(g: pd.Series, seed: int = 42) -> pd.Series:
        uniq = np.array(sorted(g.dropna().astype(str).unique()))
        rng = np.random.default_rng(seed)
        rng.shuffle(uniq)
        n = len(uniq)
        ntr, nva = int(round(n * 0.7)), int(round(n * 0.1))
        tr, va = set(uniq[:ntr]), set(uniq[ntr:ntr + nva])
        return g.astype(str).map(
            lambda x: "train" if x in tr else ("val" if x in va else "test"))

    d["old_split"] = ""
    for lab in ["real", "fake"]:
        m = d["label"] == lab
        d.loc[m, "old_split"] = split_groups(d.loc[m, "old_group"])
    old_ok = {}
    for sp in ["train", "val", "test"]:
        frozen = set(load_split_dir(root / cfg["data"]["splits"]["full"])[sp])
        old = set(d.loc[d["old_split"] == sp, "track_id"])
        old_ok[sp] = old == frozen
    out["old_sanity_split"] = old_ok
    out["checks"]["old_split_identical"] = all(old_ok.values())

    # C sensitivity on frozen split.
    train_mask = mask_for_ids(manifest, list(load_split_dir(root / cfg["data"]["splits"]["full"])["train"]))
    val_mask = mask_for_ids(manifest, list(load_split_dir(root / cfg["data"]["splits"]["full"])["val"]))
    sc = StandardScaler().fit(X[train_mask])
    Xtr, Xva, Xte = sc.transform(X[train_mask]), sc.transform(X[val_mask]), sc.transform(X[test_mask])
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced",
                                 solver="lbfgs", random_state=42).fit(Xtr, y[train_mask])
        sv = clf.decision_function(Xva)
        st = clf.decision_function(Xte)
        ev, thr = eer(y[val_mask], sv)
        m = indep_metrics(y[test_mask], st, float(thr))
        out["c_sensitivity"].append({"C": C, "val_eer": float(ev), **m})
    reported = results.loc[results["experiment"] == "baseline"].iloc[0]
    c1 = [r for r in out["c_sensitivity"] if r["C"] == 1.0][0]
    out["checks"]["c1_matches_results"] = (
        abs(c1["eer"] - reported["eer"]) < 1e-6
        and abs(c1["f1"] - reported["f1"]) < 1e-6
        and abs(c1["auc"] - reported["auc"]) < 1e-6
    )

    out["checks"] = {k: bool(v) for k, v in out["checks"].items()}
    out["all_checks_pass"] = all(out["checks"].values())
    with open(res_dir / "verification.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out["checks"], ensure_ascii=False, indent=2))
    print("threshold bands:", json.dumps(out["threshold_bands"], ensure_ascii=False, indent=2))
    print("clean diagnostics:", json.dumps(out["clean_diagnostics"], ensure_ascii=False, indent=2))
    print("C sensitivity:", json.dumps(out["c_sensitivity"], ensure_ascii=False, indent=2))
    print("wrote:", res_dir / "verification.json")


if __name__ == "__main__":
    main()
