"""实验三：鲁棒性评测——固定检测器在失真测试集上的衰减。

口径（对应《实验方案流程与指导》实验 3）：
- 检测器固定：LR 只在干净特征（feat_mean_64k）的 train 上训练，阈值取 val EER；
- 在 test 上分别评测 clean 与各失真条件，报告 EER/F1/AUC 与相对 clean 的 Δ；
- 失真特征由 exp3_distort_extract.py 预提取到 feat_dist/<条件>/，本脚本只读特征。

用法：
    python -m src.exp3_eval --config configs/exp3.yaml --data-root <根>
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml

from .baseline import fit_lr, resolve_root, score_for, split_hashes
from .data import load_features, load_manifest, load_split_dir, mask_for_ids
from .metrics import eer, group_bootstrap, metrics_at_threshold

RESULT_COLUMNS = ["experiment", "seed", "split", "condition", "eer", "f1", "auc"]
DETAIL_COLUMNS = [
    "condition", "n", "n_real", "n_fake", "threshold",
    "true_pos", "false_pos", "false_neg", "true_neg",
    "eer", "eer_ci_low", "eer_ci_high",
    "f1", "f1_ci_low", "f1_ci_high",
    "auc", "auc_ci_low", "auc_ci_high",
    "delta_eer", "delta_f1", "delta_auc",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp3.yaml")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = resolve_root(cfg, args.data_root)
    repo = Path(__file__).resolve().parents[1]
    out_dir = repo / cfg["paths"]["results"]
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(root, cfg["data"]["manifest"])
    y_all = (manifest["label"] == "fake").astype(int).to_numpy()
    groups = manifest["group"].astype(str).to_numpy()
    X_clean = load_features(
        root / cfg["data"]["feat_dir"], manifest["track_id"], int(cfg["features"]["dim"])
    )
    splits = load_split_dir(root / cfg["data"]["splits"])
    train_mask = mask_for_ids(manifest, splits["train"])
    val_mask = mask_for_ids(manifest, splits["val"])
    test_mask = mask_for_ids(manifest, splits["test"])
    test_ids = splits["test"]

    # 固定检测器：只在干净 train 上训练，阈值只来自干净 val
    model = fit_lr(X_clean[train_mask], y_all[train_mask], cfg)
    scores_clean = score_for(model, X_clean, np.ones(len(manifest), dtype=bool))
    _, threshold = eer(y_all[val_mask], scores_clean[val_mask])
    print(f"固定阈值（干净 val EER）: {threshold:.6f}")

    boot = cfg["eval"]["bootstrap"]
    result_rows: list[dict] = []
    detail_rows: list[dict] = []
    clean_ref: dict | None = None

    for cond in cfg["conditions"]:
        if cond["name"] == "clean":
            scores = scores_clean[test_mask]
        else:
            # 失真特征只提取了 test 的 track_id，顺序即 test_ids 顺序
            feats = load_features(
                root / cfg["data"]["feat_dist_dir"] / cond.get("dir", cond["name"]), test_ids,
                int(cfg["features"]["dim"]),
            )
            scores = score_for(model, feats, np.ones(len(feats), dtype=bool))
        m = metrics_at_threshold(y_all[test_mask], scores, threshold)
        ci = group_bootstrap(
            y_all[test_mask], scores, groups[test_mask], threshold,
            n_resamples=int(boot["n_resamples"]), seed=int(boot["seed"]),
            ci=float(boot["ci"]),
        )
        row = {
            "condition": cond["name"],
            "n": m["n"], "n_real": m["n_real"], "n_fake": m["n_fake"],
            "threshold": threshold,
            "true_pos": m["true_pos"], "false_pos": m["false_pos"],
            "false_neg": m["false_neg"], "true_neg": m["true_neg"],
            "eer": m["eer"], "eer_ci_low": ci["eer_ci"][0], "eer_ci_high": ci["eer_ci"][1],
            "f1": m["f1"], "f1_ci_low": ci["f1_ci"][0], "f1_ci_high": ci["f1_ci"][1],
            "auc": m["auc"], "auc_ci_low": ci["auc_ci"][0], "auc_ci_high": ci["auc_ci"][1],
            "delta_eer": np.nan, "delta_f1": np.nan, "delta_auc": np.nan,
        }
        if cond["name"] == "clean":
            clean_ref = {"eer": m["eer"], "f1": m["f1"], "auc": m["auc"]}
        elif clean_ref is not None:
            row["delta_eer"] = m["eer"] - clean_ref["eer"]
            row["delta_f1"] = m["f1"] - clean_ref["f1"]
            row["delta_auc"] = m["auc"] - clean_ref["auc"]
        result_rows.append({
            "experiment": "exp3", "seed": int(cfg["classifier"]["random_state"]),
            "split": "test", "condition": cond["name"],
            "eer": m["eer"], "f1": m["f1"], "auc": m["auc"],
        })
        detail_rows.append(row)
        print(
            f"[{cond['name']:>16}] EER={m['eer']:.4f} F1={m['f1']:.4f} AUC={m['auc']:.4f} "
            f"FP={m['false_pos']} FN={m['false_neg']}"
        )

    pd.DataFrame(result_rows, columns=RESULT_COLUMNS).to_csv(
        out_dir / "results.csv", index=False, float_format="%.6f"
    )
    pd.DataFrame(detail_rows, columns=DETAIL_COLUMNS).to_csv(
        out_dir / "details.csv", index=False, float_format="%.6f"
    )
    meta = {
        "timestamp": datetime.now().isoformat(),
        "data_root": str(root),
        "threshold": float(threshold),
        "split_hashes": split_hashes(root / cfg["data"]["splits"]),
        "versions": {
            "python": __import__("sys").version.split()[0],
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (out_dir / "run_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"产物已写入 {out_dir}")


if __name__ == "__main__":
    main()
