#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SONICS 子集 shortcut 审计。

验证检测器是否只是学到元数据/低层统计等简单痕迹，
给出 MERT 检测器必须显著超越的“元数据上限”。

用法：
  python audit_shortcut.py --data-root D:\\sonics --out D:\\sonics\\results
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

POSITIVE = "fake"


def compute_eer(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def load_ids(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def fit_eval(train_df, test_df, feat_cols):
    """在 train 上训练逻辑回归、在 test 上评 EER/AUC。"""
    def prep(d):
        d = d.copy()
        for c in feat_cols:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d[feat_cols + ["label"]].replace([np.inf, -np.inf], np.nan).dropna()
        return d

    tr = prep(train_df)
    te = prep(test_df)
    if len(tr) < 10 or len(te) < 10:
        return None
    ytr = (tr["label"].astype(str).str.lower() == POSITIVE).astype(int).values
    yte = (te["label"].astype(str).str.lower() == POSITIVE).astype(int).values
    if yte.min() == yte.max():
        return None

    sc = StandardScaler().fit(tr[feat_cols].values)
    clf = LogisticRegression(max_iter=3000, random_state=42)
    clf.fit(sc.transform(tr[feat_cols].values), ytr)
    scores = clf.predict_proba(sc.transform(te[feat_cols].values))[:, 1]
    return {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "eer": round(compute_eer(yte, scores), 4),
        "auc": round(float(roc_auc_score(yte, scores)), 4),
    }


def single_feature_auc(df, feat_cols):
    rows = []
    for c in feat_cols:
        d = df[[c, "label"]].copy()
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.replace([np.inf, -np.inf], np.nan).dropna()
        if len(d) < 10 or d["label"].astype(str).str.lower().nunique() < 2:
            continue
        y = (d["label"].astype(str).str.lower() == POSITIVE).astype(int)
        auc = float(roc_auc_score(y, d[c].values))
        rows.append({
            "feature": c,
            "auc": round(auc, 4),
            "separability": round(max(auc, 1.0 - auc), 4),
            "n": int(len(d)),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = args.data_root
    out_dir = args.out or os.path.join(root, "results")

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)

    groups = {
        "native_full": ["bitrate_kbps", "duration", "peak", "rms", "clip_ratio",
                        "max_run", "year", "year_bin", "asr_hz"],
        "matched": ["duration", "peak", "rms", "clip_ratio", "max_run",
                    "year", "year_bin", "asr_hz"],
        "loudness": ["peak", "rms", "clip_ratio", "max_run"],
    }
    groups = {k: [c for c in v if c in manifest.columns]
              for k, v in groups.items()}

    train = manifest[manifest["track_id"].isin(
        load_ids(os.path.join(root, "splits", "train.txt")))]
    test = manifest[manifest["track_id"].isin(
        load_ids(os.path.join(root, "splits", "test.txt")))]

    results = []
    for name, cols in groups.items():
        if not cols:
            continue
        r = fit_eval(train, test, cols)
        if r:
            r["condition"] = name
            results.append(r)

    feat_cols = [c for cols in groups.values() for c in cols]
    feat_rows = single_feature_auc(test, feat_cols)

    exp2_path = os.path.join(root, "splits", "exp2.json")
    if os.path.exists(exp2_path):
        with open(exp2_path, encoding="utf-8") as f:
            exp2 = json.load(f)
        fwd = exp2.get("forward", {})
        tr_ids = {str(x) for x in fwd.get("train", [])}
        te_ids = {str(x) for x in fwd.get("test", [])}
        if tr_ids and te_ids and groups.get("matched"):
            r = fit_eval(manifest[manifest["track_id"].isin(tr_ids)],
                         manifest[manifest["track_id"].isin(te_ids)],
                         groups["matched"])
            if r:
                r["condition"] = "cross_source_matched"
                results.append(r)

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(results).to_csv(
        os.path.join(out_dir, "shortcut_audit.csv"), index=False)
    pd.DataFrame(feat_rows).to_csv(
        os.path.join(out_dir, "shortcut_single_feature.csv"), index=False)

    print("== shortcut_audit ==")
    print(pd.DataFrame(results).to_string(index=False))
    print("== single_feature (test) ==")
    print(pd.DataFrame(feat_rows).to_string(index=False))


if __name__ == "__main__":
    main()
