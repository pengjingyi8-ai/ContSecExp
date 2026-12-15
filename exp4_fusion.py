#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp4：多分支晚融合（默认 MERT + 文本；可扩展 MERT多层 + MuQ + 文本）。

--acoustic-dirs：逗号分隔的声学特征目录，多目录时在分数层平均。
--split main/exp2_forward/exp2_reverse。
融合权重 w 在 val 上按 AUC 网格搜索，fusion = w*acoustic + (1-w)*text。
"""
import argparse
import json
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


def brier(y, s):
    return float(np.mean((np.asarray(s, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def ece(y, s, n_bins=10):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(s, bins) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        total += (m.sum() / len(y)) * abs(float(y[m].mean()) - float(s[m].mean()))
    return float(total)


def bootstrap_ci(fn, y, s, n_boot=1000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    n = len(y)
    vals = []
    for k in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(fn(y[i], s[i]))
    if not vals:
        return float("nan"), float("nan")
    return round(float(np.percentile(vals, 100 * alpha / 2)), 4), \
           round(float(np.percentile(vals, 100 * (1 - alpha / 2))), 4)


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_exp2_split(root, direction, id_to_y):
    with open(os.path.join(root, "splits", "exp2.json"), encoding="utf-8") as f:
        exp2 = json.load(f)
    d = exp2[direction]
    train_ids = [str(x) for x in d["train"]]
    test_ids = [str(x) for x in d["test"]]
    pos = [t for t in train_ids if id_to_y.get(t) == 1]
    neg = [t for t in train_ids if id_to_y.get(t) == 0]
    rng = np.random.default_rng(0)

    def split_stratified(lst):
        lst = list(lst)
        rng.shuffle(lst)
        n = max(1, int(round(len(lst) * 0.2)))
        return lst[n:], lst[:n]

    tr_neg, va_neg = split_stratified(neg)
    tr_pos, va_pos = split_stratified(pos)
    return tr_neg + tr_pos, va_neg + va_pos, test_ids


def load_vec(root, sub, tid):
    p = os.path.join(root, sub, f"{tid}.npy")
    if os.path.exists(p):
        return np.load(p).astype("float32")
    return None


def fit_probe(Xtr, ytr, Xva, Xte, seed):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xva))[:, 1], \
           clf.predict_proba(sc.transform(Xte))[:, 1]


def best_weight(yva, va_a, va_t):
    best_auc = -1.0
    candidates = []
    for w in np.linspace(0.0, 1.0, 21):
        s = w * va_a + (1.0 - w) * va_t
        auc = float(roc_auc_score(yva, s))
        if auc > best_auc + 1e-6:
            best_auc = auc
            candidates = [w]
        elif abs(auc - best_auc) <= 1e-6:
            candidates.append(w)
    # 多个权重并列最优（如 val 饱和时全 1.0）时，取最接近 0.5 的
    return float(min(candidates, key=lambda x: abs(x - 0.5)))


def metrics(yva, va_s, yte, te_s):
    _, thr = compute_eer_thr(yva, va_s)
    te_eer, _ = compute_eer_thr(yte, te_s)
    pred = (te_s >= thr).astype(int)
    return {"eer": round(te_eer, 4),
            "f1": round(float(f1_score(yte, pred, zero_division=0)), 4),
            "auc": round(float(roc_auc_score(yte, te_s)), 4),
            "brier": round(brier(yte, te_s), 4),
            "ece": round(ece(yte, te_s), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--acoustic-dirs", default="feat_mean_64k")
    ap.add_argument("--test-acoustic-dirs", default=None)
    ap.add_argument("--text-dir", default="feat_text")
    ap.add_argument("--tag", default="official")
    ap.add_argument("--split", default="main",
                    choices=["main", "exp2_forward", "exp2_reverse"])
    args = ap.parse_args()

    root = args.data_root
    out_dir = args.out or os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)
    acoustic_dirs = [d.strip() for d in args.acoustic_dirs.split(",") if d.strip()]
    if args.test_acoustic_dirs:
        test_acoustic_dirs = [d.strip() for d in args.test_acoustic_dirs.split(",") if d.strip()]
    else:
        test_acoustic_dirs = acoustic_dirs
    if len(test_acoustic_dirs) != len(acoustic_dirs):
        raise SystemExit("--test-acoustic-dirs 与 --acoustic-dirs 的目录数量必须一致")

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["y"] = manifest["source"].astype(str).str.lower().isin(["suno", "udio"]).astype(int)
    else:
        manifest["y"] = (manifest["label"].astype(str).str.lower() == "fake").astype(int)

    id_to_y = dict(zip(manifest["track_id"], manifest["y"]))

    if args.split == "main":
        train_ids = load_split(root, "train.txt")
        val_ids = load_split(root, "val.txt")
        test_ids = load_split(root, "test.txt")
    else:
        direction = "forward" if args.split == "exp2_forward" else "reverse"
        train_ids, val_ids, test_ids = load_exp2_split(root, direction, id_to_y)

    candidate = set(train_ids + val_ids + test_ids)
    for sub in acoustic_dirs + test_acoustic_dirs + [args.text_dir]:
        d = os.path.join(root, sub)
        if not os.path.isdir(d):
            raise SystemExit(f"特征目录不存在: {d}")
        present = {os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".npy")}
        candidate &= present
    ids = sorted(candidate)
    if not ids:
        raise SystemExit("没有同时具备所有特征目录的样本")

    A_train_mats = [np.stack([load_vec(root, sub, t) for t in ids]) for sub in acoustic_dirs]
    A_test_mats = [np.stack([load_vec(root, sub, t) for t in ids]) for sub in test_acoustic_dirs]
    T = np.stack([load_vec(root, args.text_dir, t) for t in ids])
    y = np.array([id_to_y[t] for t in ids])
    idx = {t: i for i, t in enumerate(ids)}
    tr = [idx[t] for t in train_ids if t in idx]
    va = [idx[t] for t in val_ids if t in idx]
    te = [idx[t] for t in test_ids if t in idx]

    rows = []
    seed0_te = {}
    seed0_thr = {}
    for seed in range(args.seeds):
        va_a = np.zeros(len(va), dtype=float)
        te_a = np.zeros(len(te), dtype=float)
        for Atr, Ate in zip(A_train_mats, A_test_mats):
            va_k, te_k = fit_probe(Atr[tr], y[tr], Atr[va], Ate[te], seed)
            va_a += va_k / len(A_train_mats)
            te_a += te_k / len(A_train_mats)
        va_t, te_t = fit_probe(T[tr], y[tr], T[va], T[te], seed)
        w = best_weight(y[va], va_a, va_t)
        va_f = w * va_a + (1.0 - w) * va_t
        te_f = w * te_a + (1.0 - w) * te_t
        for name, va_s, te_s in [("acoustic", va_a, te_a),
                                  ("text", va_t, te_t),
                                  ("fusion", va_f, te_f)]:
            m = metrics(y[va], va_s, y[te], te_s)
            m.update({"seed": seed, "variant": name, "tag": args.tag,
                      "split": args.split,
                      "fusion_w": round(w, 4) if name == "fusion" else None})
            rows.append(m)
            if seed == 0:
                seed0_te[name] = te_s
                seed0_thr[name] = compute_eer_thr(y[va], va_s)[1]

    df = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, f"exp4_{args.tag}_{args.split}.csv")
    df.to_csv(out_csv, index=False)
    print(df.groupby("variant")[["eer", "f1", "auc", "brier", "ece"]].agg(["mean", "std"]).round(4))

    if seed0_te:
        ci_rows = []
        for name, te_s in seed0_te.items():
            thr = seed0_thr[name]
            ci_rows.append({
                "variant": name,
                "eer_ci95": bootstrap_ci(lambda yy, ss: compute_eer_thr(yy, ss)[0], y[te], te_s),
                "f1_ci95": bootstrap_ci(lambda yy, ss: f1_score(yy, (ss >= thr).astype(int), zero_division=0), y[te], te_s),
                "auc_ci95": bootstrap_ci(lambda yy, ss: float(roc_auc_score(yy, ss)), y[te], te_s),
                "brier_ci95": bootstrap_ci(brier, y[te], te_s),
                "ece_ci95": bootstrap_ci(ece, y[te], te_s),
            })
        print(pd.DataFrame(ci_rows).to_string(index=False))
    print(f"written -> {out_csv}")


if __name__ == "__main__":
    main()
