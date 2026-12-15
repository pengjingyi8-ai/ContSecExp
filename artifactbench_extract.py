#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ArtifactBench 多生成器外推：下载、解码 FLAC、提 MERT 特征，按 generator 分组。

用法（先只下 shard_000 验证，musicgen 生成器）：
  python artifactbench_extract.py --data-root /cloud/sonics --shards 0 --device cuda

注意：ArtifactBench 音频是 FLAC，而 SONICS 的 feat_mean_64k 来自 matched 64k MP3，
存在码率域差异；本脚本按 FLAC 直接提特征，作为方向性外推，正式结论需注明此 caveat。
"""
import argparse
import io
import os

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, Wav2Vec2FeatureExtractor


def mert_mean(y_24k, model, proc, device):
    y = y_24k.astype("float32")
    y = (y - y.mean()) / (y.std() + 1e-8)
    inputs = proc(y, sampling_rate=24000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    h = out.hidden_states[-1].squeeze(0)
    return h.mean(dim=0).cpu().numpy().astype("float32")


def decode_flac(audio_bytes):
    import librosa
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = librosa.resample(y, orig_sr=sr, target_sr=24000)
    n = 24000 * 30
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def to_matched64k(y_24k):
    import soundfile as sf
    import subprocess
    import tempfile
    base = os.path.join(tempfile.mkdtemp(prefix="ab64k_"), "t")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shards", default="0")
    ap.add_argument("--mert-model", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--repo", default="intrect/artifactbench")
    ap.add_argument("--match-64k", action="store_true")
    args = ap.parse_args()

    root = args.data_root
    out_root = args.out or os.path.join(root, "feat_ab_64k" if args.match_64k else "feat_ab")
    os.makedirs(out_root, exist_ok=True)

    if args.shards == "all":
        shards = list(range(45))
    elif "-" in args.shards:
        a, b = args.shards.split("-")
        shards = list(range(int(a), int(b) + 1))
    else:
        shards = [int(args.shards)]

    proc = Wav2Vec2FeatureExtractor.from_pretrained(args.mert_model)
    mert = AutoModel.from_pretrained(args.mert_model, trust_remote_code=True).to(args.device).eval()

    rows = []
    for i in shards:
        fname = f"ai_tracks/shard_{i:03d}.parquet"
        path = hf_hub_download(repo_id=args.repo, filename=fname, repo_type="dataset")
        import pyarrow.parquet as pq
        df = pq.read_table(path).to_pandas()
        for _, row in df.iterrows():
            tid = str(row["track_id"])
            gen = str(row["generator"])
            d = os.path.join(out_root, gen)
            os.makedirs(d, exist_ok=True)
            out_p = os.path.join(d, f"{tid}.npy")
            rec = {"track_id": tid, "generator": gen,
                   "source": row.get("source"), "format": row.get("format"),
                   "label": row.get("label")}
            rows.append(rec)
            if os.path.exists(out_p):
                continue
            try:
                y = decode_flac(row["audio_bytes"])
                if args.match_64k:
                    y = to_matched64k(y)
                feat = mert_mean(y, mert, proc, args.device)
                np.save(out_p, feat)
            except Exception as e:  # noqa: BLE001
                print(f"[fail] {gen}/{tid}: {e}")
        print(f"[done shard] {i}")

    pd.DataFrame(rows).to_csv(os.path.join(out_root, "manifest.csv"), index=False)
    print(f"done -> {out_root}")


if __name__ == "__main__":
    main()
