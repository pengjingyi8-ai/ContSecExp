#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为 Exp4 准备文本特征。

- 默认：对 lyrics_clean 用 BGE-M3 提归一化嵌入 -> feat_text/{track_id}.npy
- --whisper：对 wav24k 用 Whisper large-v3 转写 -> whisper_txt/{track_id}.txt
  （转写很慢，建议先只跑 test/val，或用 faster-whisper）

用法：
  python extract_text.py --data-root D:\\sonics --device cuda
  python extract_text.py --data-root D:\\sonics --device cuda --whisper
"""
import argparse
import os

import numpy as np
import pandas as pd


def bge_m3(data_root, out_dir, device):
    from sentence_transformers import SentenceTransformer

    lyrics = pd.read_csv(os.path.join(data_root, "manifests", "lyrics_clean.csv"))
    model = SentenceTransformer("BAAI/bge-m3", device=device)
    os.makedirs(out_dir, exist_ok=True)
    for _, row in lyrics.iterrows():
        tid = str(row["track_id"])
        text = "" if pd.isna(row.get("clean")) else str(row["clean"])
        if not text.strip():
            print(f"[skip empty] {tid}")
            continue
        emb = model.encode([text], normalize_embeddings=True)[0].astype("float32")
        np.save(os.path.join(out_dir, f"{tid}.npy"), emb)
    print(f"BGE-M3 done -> {out_dir}")


def whisper(data_root, out_dir, device):
    import whisper

    manifest = pd.read_csv(os.path.join(data_root, "manifests", "final_6000.csv"))
    model = whisper.load_model("large-v3", device=device)
    os.makedirs(out_dir, exist_ok=True)
    for _, row in manifest.iterrows():
        tid = str(row["track_id"])
        wav = row.get("wav_path") if "wav_path" in manifest.columns else None
        wav_path = os.path.join(data_root, wav) if wav else os.path.join(
            data_root, "wav24k", f"{tid}.wav")
        if not os.path.exists(wav_path):
            print(f"[skip missing] {wav_path}")
            continue
        result = model.transcribe(wav_path)
        with open(os.path.join(out_dir, f"{tid}.txt"), "w", encoding="utf-8") as f:
            f.write(result["text"].strip())
    print(f"Whisper done -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--whisper", action="store_true")
    args = ap.parse_args()

    root = args.data_root
    bge_m3(root, args.out or os.path.join(root, "feat_text"), args.device)
    if args.whisper:
        whisper(root, os.path.join(root, "whisper_txt"), args.device)


if __name__ == "__main__":
    main()
