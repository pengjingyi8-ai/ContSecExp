#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FMA 真实曲跨域对照：检验检测器是否利用了 YouTube 域。

做法：用 SONICS（real + Suno/Udio）训练检测器，对 FMA 真实曲（另一来源）打分，
看 fake 概率是否接近 0。若接近 0，说明检测器不依赖 YouTube 域；若偏高，
说明存在真实来源域混杂。

用法：
  python fma_crossdomain.py --data-root /cloud/sonics --fma-dir /path/to/fma_audio --device cuda
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, Wav2Vec2FeatureExtractor


def load_audio(path, sr=24000):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def to_matched64k(y_24k):
    import soundfile as sf
    import subprocess
    import tempfile
    base = os.path.join(tempfile.mkdtemp(prefix="fma64k_"), "t")
    wav_in, mp3, wav_out = base + ".wav", base + ".mp3", base + "_out.wav"
    sf.write(wav_in, y_24k.astype("float32"), 24000)
    subprocess.run(["ffmpeg", "-y", "-i", wav_in, "-codec:a", "libmp3lame",
                    "-b:a", "64k", mp3], check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-y", "-i", mp3, "-ar", "24000", "-ac", "1",
                    wav_out], check=True, capture_output=True)
    y, _ = sf.read(wav_out, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y


def mert_mean(y_24k, model, proc, device):
    y = y_24k.astype("float32")
    y = (y - y.mean()) / (y.std() + 1e-8)
    inputs = proc(y, sampling_rate=24000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    h = out.hidden_states[-1].squeeze(0)
    return h.mean(dim=0).cpu().numpy().astype("float32")


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--fma-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-tracks", type=int, default=200)
    ap.add_argument("--mert-model", default="m-a-p/MERT-v1-330M")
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
    m = manifest.set_index("track_id")

    train = set(load_split(root, "train.txt"))
    test = set(load_split(root, "test.txt"))
    sonics_dir = os.path.join(root, "feat_mean_64k")

    def sonics_vec(t):
        p = os.path.join(sonics_dir, f"{t}.npy")
        return np.load(p).astype("float32") if os.path.exists(p) else None

    tr_real = [t for t in train if t in m.index and int(m.loc[t, "y"]) == 0
               and sonics_vec(t) is not None]
    tr_fake = [t for t in train if t in m.index and int(m.loc[t, "y"]) == 1
               and sonics_vec(t) is not None]
    Xtr = np.vstack([np.stack([sonics_vec(t) for t in tr_real]),
                     np.stack([sonics_vec(t) for t in tr_fake])])
    ytr = np.concatenate([np.zeros(len(tr_real)), np.ones(len(tr_fake))])
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=0)
    clf.fit(sc.transform(Xtr), ytr)

    te_real = [t for t in test if t in m.index and int(m.loc[t, "y"]) == 0
               and sonics_vec(t) is not None]
    X_te = np.stack([sonics_vec(t) for t in te_real])
    sonics_real_fake_prob = clf.predict_proba(sc.transform(X_te))[:, 1]

    proc = Wav2Vec2FeatureExtractor.from_pretrained(args.mert_model)
    mert = AutoModel.from_pretrained(args.mert_model, trust_remote_code=True).to(args.device).eval()

    files = sorted(glob.glob(os.path.join(args.fma_dir, "**", "*.mp3"), recursive=True))
    files = files[: args.max_tracks]
    fma_scores = []
    for fp in files:
        try:
            y = load_audio(fp)
            y = to_matched64k(y)
            feat = mert_mean(y, mert, proc, args.device)
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {fp}: {e}")
            continue
        s = clf.predict_proba(sc.transform(feat.reshape(1, -1)))[:, 1][0]
        fma_scores.append(s)

    fma_scores = np.array(fma_scores)
    print(f"SONICS test real 平均 fake 概率: {sonics_real_fake_prob.mean():.4f} "
          f"(n={len(sonics_real_fake_prob)})")
    print(f"FMA real 平均 fake 概率: {fma_scores.mean():.4f} (n={len(fma_scores)})")
    if len(fma_scores):
        print(f"FMA real fake 概率分位数: "
              f"{np.percentile(fma_scores, 10):.4f} / "
              f"{np.percentile(fma_scores, 50):.4f} / "
              f"{np.percentile(fma_scores, 90):.4f}")
    pd.DataFrame({"sonics_real_fake_prob": sonics_real_fake_prob}).to_csv(
        os.path.join(out_dir, "fma_crossdomain_sonics.csv"), index=False)
    pd.DataFrame({"fma_real_fake_prob": fma_scores}).to_csv(
        os.path.join(out_dir, "fma_crossdomain_fma.csv"), index=False)
    print(f"written -> {out_dir}")


if __name__ == "__main__":
    main()
