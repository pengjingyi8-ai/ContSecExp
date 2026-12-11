#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp5（探索）：旋律指纹——CREPE 音高统计特征 + LR。

CREPE 较慢，建议先用小样本（--n-per-class 200）跑通再看全量。
用法：
  python exp5_melody.py --data-root D:\\sonics --out D:\\sonics\\results --n-per-class 200 --seeds 3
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


def pitch_features(wav_path):
    import crepe
    try:
        _, freq, conf, _ = crepe.predict(wav_path, viterbi=True, verbose=0)
    except Exception as e:  # noqa: BLE001
        print(f"[crepe fail] {wav_path}: {e}")
        return None
    mask = conf > 0.5
    f = freq[mask]
    if len(f) < 100:
        return None
    semis = 12.0 * np.log2(f / 440.0) + 69.0
    intervals = np.diff(semis)
    intervals = intervals[np.abs(intervals) < 12]
    if len(intervals) < 10:
        return None
    hist, _ = np.histogram(intervals, bins=24, range=(-6, 6), density=True)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log(hist + 1e-12)))
    return np.array([
        float(np.mean(semis)), float(np.std(semis)), float(np.median(semis)),
        float(mask.mean()),
        entropy,
        float(np.std(np.diff(semis))),
        float(np.min(semis)), float(np.max(semis)),
    ])


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-per-class", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()

    root = args.data_root
    out_dir = args.out or os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)
    cache_path = args.cache or os.path.join(out_dir, "exp5_feat.npz")

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["src"] = manifest["source"].astype(str).str.lower()
        manifest["y"] = manifest["src"].isin(["suno", "udio"]).astype(int)
    else:
        manifest["src"] = manifest["label"].astype(str).str.lower()
        manifest["y"] = (manifest["src"] == "fake").astype(int)

    if os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=True)
        ids = list(data["ids"])
        F = data["F"]
        yy = data["y"]
    else:
        sel = []
        for src, grp in manifest.groupby("src"):
            sel.append(grp.sample(n=min(args.n_per_class, len(grp)), random_state=42))
        sub = pd.concat(sel)
        ids, F, yy = [], [], []
        for _, row in sub.iterrows():
            tid = row["track_id"]
            wav = row.get("wav_path") if "wav_path" in manifest.columns else None
            wav_path = os.path.join(root, wav) if wav else os.path.join(root, "wav24k", f"{tid}.wav")
            if not os.path.exists(wav_path):
                continue
            feat = pitch_features(wav_path)
            if feat is None:
                continue
            ids.append(tid)
            F.append(feat)
            yy.append(row["y"])
        F = np.stack(F)
        yy = np.array(yy)
        np.savez(cache_path, ids=np.array(ids), F=F, y=yy)

    tr = [i for i, t in enumerate(ids) if t in set(load_split(root, "train.txt"))]
    va = [i for i, t in enumerate(ids) if t in set(load_split(root, "val.txt"))]
    te = [i for i, t in enumerate(ids) if t in set(load_split(root, "test.txt"))]
    if len(tr) < 10 or len(va) < 10 or len(te) < 10:
        raise SystemExit("有效样本不足，先减小 --n-per-class 或检查 CREPE 是否正常")

    rows = []
    for seed in range(args.seeds):
        sc = StandardScaler().fit(F[tr])
        clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
        clf.fit(sc.transform(F[tr]), yy[tr])
        va_s = clf.predict_proba(sc.transform(F[va]))[:, 1]
        te_s = clf.predict_proba(sc.transform(F[te]))[:, 1]
        _, thr = compute_eer_thr(yy[va], va_s)
        te_eer, _ = compute_eer_thr(yy[te], te_s)
        pred = (te_s >= thr).astype(int)
        rows.append({
            "seed": seed,
            "eer": round(te_eer, 4),
            "f1": round(float(f1_score(yy[te], pred)), 4),
            "auc": round(float(roc_auc_score(yy[te], te_s)), 4),
        })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, "exp5.csv")
    df.to_csv(out_csv, index=False)
    print(df[["eer", "f1", "auc"]].agg(["mean", "std"]).round(4))
    print(f"written -> {out_csv}")


if __name__ == "__main__":
    main()
