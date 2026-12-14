#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""失真扫描：在小样本上测试多种更强失真，找出能真正打坏 MERT 声学的失真。

用法：
  python distortion_sweep.py --data-root /cloud/sonics --limit-per-class 50 --device cuda
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, Wav2Vec2FeatureExtractor


def load_audio(path, sr=24000):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def dist_mp3(src, bitrate, tmp_dir):
    base = os.path.splitext(os.path.basename(src))[0]
    out_mp3 = os.path.join(tmp_dir, f"{base}_{bitrate}.mp3")
    out_wav = os.path.join(tmp_dir, f"{base}_{bitrate}.wav")
    subprocess.run(["ffmpeg", "-y", "-i", src, "-codec:a", "libmp3lame",
                    "-b:a", bitrate, out_mp3], check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-y", "-i", out_mp3, "-ar", "24000", "-ac", "1",
                    out_wav], check=True, capture_output=True)
    return load_audio(out_wav)


def dist_resample(src, target_sr, tmp_dir):
    import librosa
    y = load_audio(src, 24000)
    y = librosa.resample(y, orig_sr=24000, target_sr=target_sr)
    return librosa.resample(y, orig_sr=target_sr, target_sr=24000)


def dist_noise(src, snr_db, tmp_dir):
    import hashlib
    y = load_audio(src, 24000)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    seed = int(hashlib.md5(src.encode()).hexdigest()[:8], 16)
    noise = np.random.default_rng(seed).normal(0.0, rms / (10 ** (snr_db / 20)), len(y))
    return y + noise


def dist_reverse(src, tmp_dir):
    y = load_audio(src, 24000)
    return y[::-1]


def dist_pitch(src, semitones, tmp_dir):
    import librosa
    y = load_audio(src, 24000)
    return librosa.effects.pitch_shift(y, sr=24000, n_steps=semitones)


def dist_speed_pitch(src, rate, tmp_dir):
    import librosa
    y = load_audio(src, 24000)
    return librosa.resample(y, orig_sr=int(24000 * rate), target_sr=24000)


DISTORTIONS = {
    "mp3_16": lambda s, t: dist_mp3(s, "16k", t),
    "mp3_8": lambda s, t: dist_mp3(s, "8k", t),
    "resample4k": lambda s, t: dist_resample(s, 4000, t),
    "noise10db": lambda s, t: dist_noise(s, 10, t),
    "noise0db": lambda s, t: dist_noise(s, 0, t),
    "reverse": lambda s, t: dist_reverse(s, t),
    "pitch+4": lambda s, t: dist_pitch(s, 4, t),
    "pitch-4": lambda s, t: dist_pitch(s, -4, t),
    "speed_pitch_0.9": lambda s, t: dist_speed_pitch(s, 0.9, t),
}


def mert_mean(wav_24k, model, proc, device):
    y = wav_24k.astype("float32")
    y = (y - y.mean()) / (y.std() + 1e-8)
    inputs = proc(y, sampling_rate=24000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    h = out.hidden_states[-1].squeeze(0)
    return h.mean(dim=0).cpu().numpy().astype("float32")


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-per-class", type=int, default=50)
    ap.add_argument("--mert-model", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--distortions", default=",".join(DISTORTIONS.keys()))
    args = ap.parse_args()

    root = args.data_root
    out_root = args.out or os.path.join(root, "feat_sweep")
    dists = [d.strip() for d in args.distortions.split(",") if d.strip()]
    tmp_dir = tempfile.mkdtemp(prefix="sweep_")

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["src"] = manifest["source"].astype(str).str.lower()
        manifest["y"] = manifest["src"].isin(["suno", "udio"]).astype(int)
    else:
        manifest["src"] = manifest["label"].astype(str).str.lower()
        manifest["y"] = (manifest["src"] == "fake").astype(int)

    sel = []
    for src, grp in manifest.groupby("src"):
        sel.append(grp.sample(n=min(args.limit_per_class, len(grp)), random_state=42))
    sub = pd.concat(sel)
    id2y = dict(zip(manifest["track_id"], manifest["y"]))

    proc = Wav2Vec2FeatureExtractor.from_pretrained(args.mert_model)
    mert = AutoModel.from_pretrained(args.mert_model, trust_remote_code=True).to(args.device).eval()

    train = set(load_split(root, "train.txt"))
    test = set(load_split(root, "test.txt"))

    for dist in ["clean"] + dists:
        d = os.path.join(out_root, dist)
        os.makedirs(d, exist_ok=True)
        for _, row in sub.iterrows():
            tid = row["track_id"]
            out_p = os.path.join(d, f"{tid}.npy")
            if os.path.exists(out_p):
                continue
            src_wav = os.path.join(root, "wav24k", f"{tid}.wav")
            if not os.path.exists(src_wav):
                continue
            try:
                y = load_audio(src_wav) if dist == "clean" else DISTORTIONS[dist](src_wav, tmp_dir)
                n = 24000 * 30
                y = np.pad(y, (0, max(0, n - len(y))))[:n]
                feat = mert_mean(y, mert, proc, args.device)
            except Exception as e:  # noqa: BLE001
                print(f"[fail] {tid} {dist}: {e}")
                continue
            np.save(out_p, feat)
        print(f"[done features] {dist}")

    rows = []
    for dist in ["clean"] + dists:
        d = os.path.join(out_root, dist)
        ids = [os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".npy")]
        tr = [t for t in ids if t in train]
        te = [t for t in ids if t in test]
        if len(tr) < 10 or len(te) < 10:
            continue
        Xtr = np.stack([np.load(os.path.join(d, f"{t}.npy")) for t in tr])
        Xte = np.stack([np.load(os.path.join(d, f"{t}.npy")) for t in te])
        ytr = np.array([id2y[t] for t in tr])
        yte = np.array([id2y[t] for t in te])
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=0)
        clf.fit(sc.transform(Xtr), ytr)
        te_s = clf.predict_proba(sc.transform(Xte))[:, 1]
        rows.append({"distortion": dist, "eer": round(eer(yte, te_s), 4),
                     "auc": round(float(roc_auc_score(yte, te_s)), 4),
                     "n_train": len(tr), "n_test": len(te)})

    df = pd.DataFrame(rows).sort_values("eer", ascending=False)
    print(df.to_string(index=False))
    out_csv = os.path.join(out_root, "sweep_result.csv")
    df.to_csv(out_csv, index=False)
    print(f"written -> {out_csv}")


if __name__ == "__main__":
    main()
