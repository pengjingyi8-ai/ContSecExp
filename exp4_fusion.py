#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp4：声学 + 文本晚融合。

前提：feat_mean_64k 已交付；feat_text 由 extract_text.py 产出。
融合采用分数平均（声学/文本两分支各训逻辑回归，取概率均值），阈值在 val 上取 EER 点。
要换 Whisper 转写文本，用另一套 feat_text_whisper 目录再跑一次并给 --tag。

用法：
  python exp4_fusion.py --data-root D:\\sonics --out D:\\sonics\\results --seeds 5
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler


def compute_eer_thr(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(thr[i])


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_vec(root, sub, tid):
    p = os.path.join(root, sub, f"{tid}.npy")
    if os.path.exists(p):
        return np.load(p).astype("float32")
    return None


def fit_probe(Xtr, ytr, Xva, Xte, seed):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xva))[:, 1], \
           clf.predict_proba(sc.transform(Xte))[:, 1]


def metrics(yva, va_s, yte, te_s):
    _, thr = compute_eer_thr(yva, va_s)
    te_eer, _ = compute_eer_thr(yte, te_s)
    pred = (te_s >= thr).astype(int)
    return {
        "eer": round(te_eer, 4),
        "f1": round(float(f1_score(yte, pred)), 4),
        "auc": round(float(roc_auc_score(yte, te_s)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--acoustic-dir", default="feat_mean_64k")
    ap.add_argument("--text-dir", default="feat_text")
    ap.add_argument("--tag", default="official")
    args = ap.parse_args()

    root = args.data_root
    out_dir = args.out or os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["y"] = manifest["source"].astype(str).str.lower().isin(["suno", "udio"]).astype(int)
    else:
        manifest["y"] = (manifest["label"].astype(str).str.lower() == "fake").astype(int)

    train_ids = load_split(root, "train.txt")
    val_ids = load_split(root, "val.txt")
    test_ids = load_split(root, "test.txt")
    id_to_y = dict(zip(manifest["track_id"], manifest["y"]))

    ids = []
    for tid in set(train_ids + val_ids + test_ids):
        if load_vec(root, args.acoustic_dir, tid) is not None and \
           load_vec(root, args.text_dir, tid) is not None:
            ids.append(tid)
    if not ids:
        raise SystemExit("没有同时具备声学与文本特征的样本，先运行 extract_text.py")

    A = np.stack([load_vec(root, args.acoustic_dir, t) for t in ids])
    T = np.stack([load_vec(root, args.text_dir, t) for t in ids])
    y = np.array([id_to_y[t] for t in ids])
    idx = {t: i for i, t in enumerate(ids)}
    tr = [idx[t] for t in train_ids if t in idx]
    va = [idx[t] for t in val_ids if t in idx]
    te = [idx[t] for t in test_ids if t in idx]

    rows = []
    for seed in range(args.seeds):
        va_a, te_a = fit_probe(A[tr], y[tr], A[va], A[te], seed)
        va_t, te_t = fit_probe(T[tr], y[tr], T[va], T[te], seed)
        va_f = (va_a + va_t) / 2.0
        te_f = (te_a + te_t) / 2.0
        for name, va_s, te_s in [("acoustic", va_a, te_a),
                                  ("text", va_t, te_t),
                                  ("fusion", va_f, te_f)]:
            m = metrics(y[va], va_s, y[te], te_s)
            m.update({"seed": seed, "variant": name, "tag": args.tag})
            rows.append(m)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, f"exp4_{args.tag}.csv")
    df.to_csv(out_csv, index=False)
    print(df.groupby("variant")[["eer", "f1", "auc"]].agg(["mean", "std"]).round(4))
    print(f"written -> {out_csv}")


if __name__ == "__main__":
    main()
