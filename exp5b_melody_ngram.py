#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 5b（探索·止损）：旋律音符级 n-gram 特征 + LR。

与 exp5 的区别：不再只算音高统计量，而是把 f0 离散成音符序列，提取
音级直方图、音程 unigram/bigram、节奏统计等结构化特征。
可选 --demucs 先做人声分离，再对 vocals 提旋律。

止损线：n-per-class 取 100~150，若 test AUC < 0.6 或与 0.5 无显著差异，
记为阴性并停止，不跑全量 6000。

用法：
  python exp5b_melody_ngram.py --data-root /cloud/sonics \
    --n-per-class 100 --seeds 1 --crepe-model full --device cuda --demucs
"""
import argparse
import os
import shutil
import subprocess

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


def vocal_stem(wav_path, demucs_out, device):
    if shutil.which("demucs") is None:
        return None
    base = os.path.splitext(os.path.basename(wav_path))[0]
    vocal = os.path.join(demucs_out, "htdemucs", base, "vocals.wav")
    if os.path.exists(vocal):
        return vocal
    cmd = ["demucs", "--two-stems=vocals", "-d", device, "-o", demucs_out, wav_path]
    subprocess.run(cmd, check=False, capture_output=True)
    return vocal if os.path.exists(vocal) else None


def f0_contour(wav_path, device, crepe_model, periodicity_thr):
    import librosa
    import torch
    import torchcrepe
    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    audio = torch.from_numpy(y).float().unsqueeze(0)
    if device == "cuda":
        audio = audio.cuda()
    f0, periodicity = torchcrepe.predict(
        audio, sr, hop_length=160, fmin=50, fmax=2006,
        model=crepe_model, batch_size=2048, device=device,
        return_periodicity=True)
    freq = f0.squeeze(0).cpu().numpy()
    peri = periodicity.squeeze(0).cpu().numpy()
    mask = ~np.isnan(freq) & (freq > 0) & (peri > periodicity_thr)
    semis = 12.0 * np.log2(freq / 440.0) + 69.0
    return semis, mask


def note_features(semis, mask, hop_s=160.0 / 16000.0):
    """把 voiced 帧聚成音符，输出音级直方图 + 音程 n-gram + 节奏统计。"""
    notes = []
    cur = []
    for i in range(len(semis)):
        if not mask[i]:
            if cur:
                notes.append((float(np.median(cur)), len(cur)))
                cur = []
            continue
        s = float(semis[i])
        if cur and abs(s - np.median(cur)) > 0.5:
            notes.append((float(np.median(cur)), len(cur)))
            cur = [s]
        else:
            cur.append(s)
    if cur:
        notes.append((float(np.median(cur)), len(cur)))
    notes = [n for n in notes if n[1] >= 3]
    if len(notes) < 5:
        return None

    midi = np.array([n[0] for n in notes])
    durs = np.array([n[1] for n in notes], dtype="float64") * hop_s

    pc = (np.round(midi).astype(int) % 12)
    pc_hist = np.bincount(pc, minlength=12).astype("float64")
    pc_hist = pc_hist / (pc_hist.sum() + 1e-9)

    iv = np.diff(midi)
    iv = iv[np.abs(iv) <= 24]
    if len(iv) == 0:
        return None
    iv_hist = np.histogram(iv, bins=25, range=(-12.5, 12.5))[0].astype("float64")
    iv_hist = iv_hist / (iv_hist.sum() + 1e-9)

    if len(iv) >= 2:
        dirs = np.where(iv < -1, -1, np.where(iv > 1, 1, 0))
        bigram = dirs[:-1] * 3 + dirs[1:] + 4
        bigram = bigram[(bigram >= 0) & (bigram <= 8)]
        iv2_hist = np.bincount(bigram, minlength=9).astype("float64")
        iv2_hist = iv2_hist / (iv2_hist.sum() + 1e-9)
    else:
        iv2_hist = np.zeros(9)

    feat = np.concatenate([
        pc_hist,
        iv_hist,
        iv2_hist,
        np.array([
            float(np.mean(midi)),
            float(np.std(midi)),
            float(np.mean(durs)),
            float(np.std(durs)),
            float(len(notes) / max(1.0, len(semis) * hop_s)),
            float(mask.mean()),
        ]),
    ])
    return feat.astype("float32")


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-per-class", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--crepe-model", default="full")
    ap.add_argument("--periodicity-thr", type=float, default=0.3)
    ap.add_argument("--demucs", action="store_true")
    ap.add_argument("--demucs-out", default=None)
    args = ap.parse_args()

    root = args.data_root
    out_dir = args.out or os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)
    cache_path = args.cache or os.path.join(out_dir, "exp5b_feat.npz")
    demucs_out = args.demucs_out or os.path.join(out_dir, "demucs")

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
            wav_path = os.path.join(root, "wav24k", f"{tid}.wav")
            if not os.path.exists(wav_path):
                continue
            pitch_wav = wav_path
            if args.demucs:
                stem = vocal_stem(wav_path, demucs_out, args.device)
                if stem is not None:
                    pitch_wav = stem
                else:
                    print(f"[demucs missing, fallback mixed] {tid}")
            try:
                semis, mask = f0_contour(pitch_wav, args.device, args.crepe_model,
                                         args.periodicity_thr)
            except Exception as e:  # noqa: BLE001
                print(f"[crepe fail] {tid}: {e}")
                continue
            feat = note_features(semis, mask)
            if feat is None:
                continue
            ids.append(tid)
            F.append(feat)
            yy.append(row["y"])
        if len(ids) == 0:
            raise SystemExit("没有提取到任何有效旋律特征，检查 CREPE 是否正常")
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
        clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=seed)
        clf.fit(sc.transform(F[tr]), yy[tr])
        va_s = clf.predict_proba(sc.transform(F[va]))[:, 1]
        te_s = clf.predict_proba(sc.transform(F[te]))[:, 1]
        _, thr = compute_eer_thr(yy[va], va_s)
        te_eer, _ = compute_eer_thr(yy[te], te_s)
        pred = (te_s >= thr).astype(int)
        rows.append({
            "seed": seed,
            "eer": round(te_eer, 4),
            "f1": round(float(f1_score(yy[te], pred, zero_division=0)), 4),
            "auc": round(float(roc_auc_score(yy[te], te_s)), 4),
        })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, "exp5b.csv")
    df.to_csv(out_csv, index=False)
    print(df[["eer", "f1", "auc"]].agg(["mean", "std"]).round(4))
    print(f"written -> {out_csv}")


if __name__ == "__main__":
    main()
