#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验三批量特征提取：clean + 10 种失真 × test 集，MERT 批量 GPU 推理。

- 与 exp3_distort_extract.py 同协议（librosa 解码 → 失真 → 截断 720000 → per-clip 归一化 → MERT 末层均值）。
- 新增：批量推理（同长度波形可拼 batch）、断点续跑（已存在的 npy 跳过）、--ffmpeg-bin。
- clean 条件也重提（feat_dist/clean/），作为「同管线干净对照」，用于排除解码路径混杂。

用法：
  python exp3_extract_batch.py --data-root <根> --ids-file splits/test.txt \
      --device cuda --batch-size 4 --ffmpeg-bin <ffmpeg 路径>
"""
import argparse
import os
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

N = 24000 * 30  # 统一截断/补齐长度


def load_audio(path, sr=24000):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def distort_mp3(src_path, bitrate, tmp_dir, ffmpeg_bin):
    base = os.path.splitext(os.path.basename(src_path))[0]
    out_mp3 = os.path.join(tmp_dir, f"{base}_{bitrate}.mp3")
    out_wav = os.path.join(tmp_dir, f"{base}_{bitrate}.wav")
    subprocess.run([ffmpeg_bin, "-y", "-i", src_path, "-codec:a", "libmp3lame",
                    "-b:a", bitrate, out_mp3], check=True, capture_output=True)
    subprocess.run([ffmpeg_bin, "-y", "-i", out_mp3, "-ar", "24000", "-ac", "1",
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


def distort_speed_pitch(src_path, rate):
    import librosa
    y = load_audio(src_path, 24000)
    return librosa.resample(y, orig_sr=int(24000 * rate), target_sr=24000)


def apply_distortion(src_path, dist, tmp_dir, ffmpeg_bin):
    if dist == "clean":
        return load_audio(src_path)
    if dist == "mp3_32":
        return distort_mp3(src_path, "32k", tmp_dir, ffmpeg_bin)
    if dist == "mp3_64":
        return distort_mp3(src_path, "64k", tmp_dir, ffmpeg_bin)
    if dist == "mp3_8":
        return distort_mp3(src_path, "8k", tmp_dir, ffmpeg_bin)
    if dist == "mp3_128":
        return distort_mp3(src_path, "128k", tmp_dir, ffmpeg_bin)
    if dist == "noise0db":
        return distort_noise(src_path, 0, tmp_dir)
    if dist == "resample8k":
        return distort_resample8k(src_path)
    if dist == "speed_up":
        return distort_speed(src_path, 1.1)
    if dist == "speed_down":
        return distort_speed(src_path, 0.9)
    if dist == "speed_pitch_up":
        return distort_speed_pitch(src_path, 1.1)
    if dist == "speed_pitch_down":
        return distort_speed_pitch(src_path, 0.9)
    raise ValueError(dist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ids-file", default=None, help="只提取该文件列出的 track_id")
    ap.add_argument("--mert-model", default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--ffmpeg-bin", default="ffmpeg")
    ap.add_argument("--distortions",
                    default="clean,mp3_128,mp3_64,mp3_32,mp3_8,resample8k,"
                            "speed_up,speed_down,speed_pitch_up,speed_pitch_down,noise0db")
    args = ap.parse_args()

    root = args.data_root
    out_root = args.out or os.path.join(root, "feat_dist")
    dists = [d.strip() for d in args.distortions.split(",") if d.strip()]
    tmp_dir = tempfile.mkdtemp(prefix="exp3_")

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if args.ids_file:
        with open(args.ids_file, encoding="utf-8") as f:
            ids = {line.strip() for line in f if line.strip()}
        sub = manifest[manifest["track_id"].isin(ids)].copy()
    else:
        sub = manifest
    print(f"[plan] {len(sub)} 条 × {len(dists)} 条件 = {len(sub) * len(dists)} 次提取", flush=True)

    mert = AutoModel.from_pretrained(args.mert_model, trust_remote_code=True).to(args.device).eval()

    # 待办清单（跳过已有结果）
    todo = []
    for _, row in sub.iterrows():
        tid = row["track_id"]
        src_mp3 = os.path.join(root, "matched_mp3_64", f"{tid}.mp3")
        src_wav = os.path.join(root, "wav24k", f"{tid}.wav")
        src = src_mp3 if os.path.exists(src_mp3) else src_wav
        if not os.path.exists(src):
            print(f"[skip missing] {tid}", flush=True)
            continue
        for dist in dists:
            out_p = os.path.join(out_root, dist, f"{tid}.npy")
            if not os.path.exists(out_p):
                todo.append((tid, src, dist))
    print(f"[todo] {len(todo)} 次提取", flush=True)

    done, t0 = 0, time.time()
    while todo:
        batch, wave_batch = [], []
        # 组装一个 batch（同长度，截断/补齐到 N）
        while todo and len(batch) < args.batch_size:
            tid, src, dist = todo.pop(0)
            try:
                yd = apply_distortion(src, dist, tmp_dir, args.ffmpeg_bin)
            except Exception as e:  # noqa: BLE001
                print(f"[distort fail] {tid} {dist}: {e}", flush=True)
                continue
            yd = np.pad(yd, (0, N - len(yd))) if len(yd) < N else yd[:N]
            y32 = yd.astype("float32")
            y32 = (y32 - y32.mean()) / (y32.std() + 1e-8)
            batch.append((tid, dist))
            wave_batch.append(y32)
        if not batch:
            continue
        with torch.no_grad():
            # MERT 自定义 forward 直接吃 (B, 1, T) 原始波形（已 per-clip 归一化）
            wav_t = torch.tensor(np.stack(wave_batch), dtype=torch.float32,
                                 device=args.device)
            out = mert(input_values=wav_t, output_hidden_states=True)
        feats = out.hidden_states[-1].mean(dim=1).cpu().numpy().astype("float32")
        for (tid, dist), feat in zip(batch, feats):
            out_p = os.path.join(out_root, dist, f"{tid}.npy")
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            np.save(out_p, feat)
        done += len(batch)
        if done % 100 == 0 or done == len(sub) * len(dists):
            el = time.time() - t0
            print(f"[progress] {done} 完成 / {len(todo)} 待办, {el:.0f}s, "
                  f"{(el / max(done, 1)):.2f}s/条", flush=True)

    print(f"done -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
