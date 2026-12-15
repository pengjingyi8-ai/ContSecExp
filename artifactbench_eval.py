#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ArtifactBench leave-one-out 外推评测。

对每个 ArtifactBench 生成器 G：用 SONICS（real + Suno/Udio）训练 MERT+LR 检测器，
在「SONICS real vs G」上评测，报告 EER/AUC。低 EER=能识别该生成器为 fake，
高 EER=对该生成器失效（生成器特定）。

注意：SONICS 特征来自 matched 64k MP3，ArtifactBench 特征来自 FLAC，存在码率域差异，
这是方向性外推，正式结论需注明。

用法：
  python artifactbench_eval.py --data-root /cloud/sonics
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def load_vec(dirpath, tid):
    p = os.path.join(dirpath, f"{tid}.npy")
    if os.path.exists(p):
        return np.load(p).astype("float32")
    return None


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sonics-dir", default="feat_mean_64k")
    ap.add_argument("--ab-dir", default="feat_ab")
    args = ap.parse_args()

    root = args.data_root
    out_dir = args.out or os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["src"] = manifest["source"].astype(str).str.lower()
    else:
        manifest["src"] = manifest["label"].astype(str).str.lower()
    manifest["y"] = manifest["src"].isin(["suno", "udio"]).astype(int)
    id2y = dict(zip(manifest["track_id"], manifest["y"]))

    train = set(load_split(root, "train.txt"))
    test = set(load_split(root, "test.txt"))
    sonics_dir = os.path.join(root, args.sonics_dir)

    # 训练集：SONICS train（real + Suno/Udio）
    Xtr, ytr = [], []
    for t in train:
        if t not in id2y:
            continue
        v = load_vec(sonics_dir, t)
        if v is not None:
            Xtr.append(v)
            ytr.append(id2y[t])
    Xtr = np.stack(Xtr)
    ytr = np.array(ytr)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=0)
    clf.fit(sc.transform(Xtr), ytr)

    # SONICS test 的 real 参考
    real_te = [t for t in test if t in id2y and id2y[t] == 0]
    X_real = np.stack([load_vec(sonics_dir, t) for t in real_te
                       if load_vec(sonics_dir, t) is not None])

    ab_manifest = pd.read_csv(os.path.join(root, args.ab_dir, "manifest.csv"))
    ab_manifest["track_id"] = ab_manifest["track_id"].astype(str)

    rows = []
    for gen, grp in ab_manifest.groupby("generator"):
        d = os.path.join(root, args.ab_dir, gen)
        if not os.path.isdir(d):
            continue
        G = []
        for tid in grp["track_id"]:
            v = load_vec(d, tid)
            if v is not None:
                G.append(v)
        if len(G) < 10:
            continue
        Xg = np.stack(G)
        Xte = np.vstack([X_real, Xg])
        yte = np.concatenate([np.zeros(len(X_real)), np.ones(len(Xg))])
        s = clf.predict_proba(sc.transform(Xte))[:, 1]
        rows.append({"generator": gen, "n": int(len(Xg)),
                     "eer": round(eer(yte, s), 4),
                     "auc": round(float(roc_auc_score(yte, s)), 4)})

    df = pd.DataFrame(rows).sort_values("eer", ascending=False)
    print(df.to_string(index=False))
    out_csv = os.path.join(out_dir, "artifactbench_leaveoneout.csv")
    df.to_csv(out_csv, index=False)
    print(f"written -> {out_csv}")


if __name__ == "__main__":
    main()
