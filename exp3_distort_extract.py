#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp3：失真音频的 MERT 特征重提取。

对 matched_mp3_64 施加失真，再用与 feat_mean_64k 一致的协议
（MERT 最后一层均值池化 + per-clip 零均值/单位方差）重提特征。

用法（小规模）：
  python exp3_distort_extract.py --data-root /cloud/sonics --limit-per-class 50 --device cuda
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor


def load_audio(path, sr=24000):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def distort_mp3(src_path, bitrate, tmp_dir):
    base = os.path.splitext(os.path.basename(src_path))[0]
    out_mp3 = os.path.join(tmp_dir, f"{base}_{bitrate}.mp3")
    out_wav = os.path.join(tmp_dir, f"{base}_{bitrate}.wav")
    subprocess.run(["ffmpeg", "-y", "-i", src_path, "-codec:a", "libmp3lame",
                    "-b:a", bitrate, out_mp3], check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-y", "-i", out_mp3, "-ar", "24000", "-ac", "1",
                    out_wav], check=True, capture_output=True)
    return load_audio(out_wav)


def distort_resample8k(src_path):
    import librosa
    y = load_audio(src_path, 24000)
    y = librosa.resample(y, orig_sr=24000, target_sr=8000)
    return librosa.resample(y, orig_sr=8000, target_sr=24000)


def distort_noise(src_path, snr_db, tmp_dir):
    import hashlib
    y = load_audio(src_path, 24000)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    seed = int(hashlib.md5(src_path.encode()).hexdigest()[:8], 16)
    noise = np.random.default_rng(seed).normal(0.0, rms / (10 ** (snr_db / 20)), len(y))
    return y + noise


def distort_speed(src_path, rate):
    import librosa
    y = load_audio(src_path, 24000)
    return librosa.effects.time_stretch(y, rate=rate)


def apply_distortion(src_path, dist, tmp_dir):
    if dist == "clean":
        return load_audio(src_path)
    if dist == "mp3_32":
        return distort_mp3(src_path, "32k", tmp_dir)
    if dist == "mp3_8":
        return distort_mp3(src_path, "8k", tmp_dir)
    if dist == "mp3_128":
        return distort_mp3(src_path, "128k", tmp_dir)
    if dist == "noise0db":
        return distort_noise(src_path, 0, tmp_dir)
    if dist == "resample8k":
        return distort_resample8k(src_path)
    if dist == "speed_up":
        return distort_speed(src_path, 1.1)
    if dist == "speed_down":
        return distort_speed(src_path, 0.9)
    raise ValueError(dist)


def mert_mean(wav_24k, model, proc, device):
    y = wav_24k.astype("float32")
    y = (y - y.mean()) / (y.std() + 1e-8)  # per-clip 归一化，与交付协议一致
    inputs = proc(y, sampling_rate=24000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    h = out.hidden_states[-1].squeeze(0)
    return h.mean(dim=0).cpu().numpy().astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-per-class", type=int, default=0)
    ap.add_argument("--mert-model", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--distortions", default="clean,mp3_32,mp3_128,resample8k,speed_up,speed_down")
    args = ap.parse_args()

    root = args.data_root
    out_root = args.out or os.path.join(root, "feat_dist")
    dists = [d.strip() for d in args.distortions.split(",") if d.strip()]
    tmp_dir = tempfile.mkdtemp(prefix="exp3_")

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["src"] = manifest["source"].astype(str).str.lower()
    else:
        manifest["src"] = manifest["label"].astype(str).str.lower()

    if args.limit_per_class > 0:
        sel = []
        for src, grp in manifest.groupby("src"):
            sel.append(grp.sample(n=min(args.limit_per_class, len(grp)), random_state=42))
        sub = pd.concat(sel)
    else:
        sub = manifest

    proc = Wav2Vec2FeatureExtractor.from_pretrained(args.mert_model)
    mert = AutoModel.from_pretrained(args.mert_model, trust_remote_code=True).to(args.device).eval()

    for _, row in sub.iterrows():
        tid = row["track_id"]
        src_mp3 = os.path.join(root, "matched_mp3_64", f"{tid}.mp3")
        src_wav = os.path.join(root, "wav24k", f"{tid}.wav")
        src = src_mp3 if os.path.exists(src_mp3) else src_wav
        if not os.path.exists(src):
            print(f"[skip missing] {tid}")
            continue
        for dist in dists:
            out_p = os.path.join(out_root, dist, f"{tid}.npy")
            if os.path.exists(out_p):
                continue
            try:
                yd = apply_distortion(src, dist, tmp_dir)
            except Exception as e:  # noqa: BLE001
                print(f"[distort fail] {tid} {dist}: {e}")
                continue
            n = 24000 * 30
            if len(yd) < n:
                yd = np.pad(yd, (0, n - len(yd)))
            else:
                yd = yd[:n]
            try:
                feat = mert_mean(yd, mert, proc, args.device)
            except Exception as e:  # noqa: BLE001
                print(f"[mert fail] {tid} {dist}: {e}")
                continue
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            np.save(out_p, feat)
        print(f"[ok] {tid}")

    print(f"done -> {out_root}")


if __name__ == "__main__":
    main()
