#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在难切分上选最优 MERT 层：输出每层 EER/AUC 排名与 best_mert_layer.txt。

默认 --split exp2_forward（Train real+Suno -> Eval real+Udio），有 headroom；
--split main 用冻结 train/val，但 matched64k 已饱和，只作参考。
"""
import argparse
import json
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


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_exp2_split(root, direction):
    with open(os.path.join(root, "splits", "exp2.json"), encoding="utf-8") as f:
        exp2 = json.load(f)
    d = exp2[direction]
    return [str(x) for x in d["train"]], [str(x) for x in d["test"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--layers", default="4,8,12,16,20,24")
    ap.add_argument("--feat-root", default="feat_multi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="exp2_forward",
                    choices=["exp2_forward", "exp2_reverse", "main"])
    args = ap.parse_args()

    root = args.data_root
    feat_root = os.path.join(root, args.feat_root)
    layers = [int(x) for x in args.layers.split(",")]

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["y"] = manifest["source"].astype(str).str.lower().isin(["suno", "udio"]).astype(int)
    else:
        manifest["y"] = (manifest["label"].astype(str).str.lower() == "fake").astype(int)
    id2y = dict(zip(manifest["track_id"], manifest["y"]))

    if args.split == "main":
        train = set(load_split(root, "train.txt"))
        eval_ids = set(load_split(root, "val.txt"))
        metric = "val"
    else:
        direction = "forward" if args.split == "exp2_forward" else "reverse"
        train, eval_ids = load_exp2_split(root, direction)
        train = set(train)
        eval_ids = set(eval_ids)
        metric = "test"

    rows = []
    for l in layers:
        d = os.path.join(feat_root, "mert_layers", str(l))
        if not os.path.isdir(d):
            continue
        ids = [os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".npy")]
        tr = [t for t in ids if t in train]
        ev = [t for t in ids if t in eval_ids]
        if len(tr) < 10 or len(ev) < 10:
            continue
        Xtr = np.stack([np.load(os.path.join(d, f"{t}.npy")) for t in tr])
        Xev = np.stack([np.load(os.path.join(d, f"{t}.npy")) for t in ev])
        ytr = np.array([id2y[t] for t in tr])
        yev = np.array([id2y[t] for t in ev])
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=args.seed)
        clf.fit(sc.transform(Xtr), ytr)
        ev_s = clf.predict_proba(sc.transform(Xev))[:, 1]
        rows.append({"layer": l,
                     f"{metric}_eer": round(eer(yev, ev_s), 4),
                     f"{metric}_auc": round(float(roc_auc_score(yev, ev_s)), 4),
                     "n_train": len(tr)})

    df = pd.DataFrame(rows).sort_values(f"{metric}_eer")
    print(df.to_string(index=False))
    if len(df):
        best = int(df.iloc[0]["layer"])
        with open(os.path.join(feat_root, "best_mert_layer.txt"), "w") as f:
            f.write(str(best))
        print(f"best layer (lowest {metric} EER) -> {best}")


if __name__ == "__main__":
    main()
