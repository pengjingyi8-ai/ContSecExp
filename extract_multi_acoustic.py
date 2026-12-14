#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提取 MERT 多层 + MuQ 声学特征（小规模验证用）。

用法：
  python extract_multi_acoustic.py --data-root /cloud/sonics --limit-per-class 100 --device cuda
  # 从人声分离后的 flat 目录提取：
  python extract_multi_acoustic.py --data-root /cloud/sonics --audio-dir /cloud/sonics/vocals_flat --limit-per-class 50
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor


def load_audio(path, sr):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def load_exp2_split(root, direction):
    with open(os.path.join(root, "splits", "exp2.json"), encoding="utf-8") as f:
        exp2 = json.load(f)
    d = exp2[direction]
    return [str(x) for x in d["train"]], [str(x) for x in d["test"]]


def extract_mert_layers(wav_path, model, proc, layers, device):
    y = load_audio(wav_path, 24000)
    inputs = proc(y, sampling_rate=24000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    feats = {}
    for l in layers:
        h = out.hidden_states[l].squeeze(0)
        feats[l] = h.mean(dim=0).cpu().numpy().astype("float32")
    return feats


def extract_muq(wav_path, muq, device):
    y = load_audio(wav_path, 16000)
    wav = torch.from_numpy(y).float().unsqueeze(0).to(device)
    with torch.no_grad():
        try:
            out = muq(input_values=wav)
        except TypeError:
            out = muq(wav)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return h.squeeze(0).mean(dim=0).cpu().numpy().astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-per-class", type=int, default=100)
    ap.add_argument("--mert-model", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--muq-model", default="OpenMuQ/MuQ-large-msd-iter")
    ap.add_argument("--mert-layers", default="4,8,12,16,20,24")
    ap.add_argument("--audio-dir", default=None)
    ap.add_argument("--skip-muq", action="store_true")
    ap.add_argument("--split", default="main",
                    choices=["main", "exp2_forward", "exp2_reverse"])
    args = ap.parse_args()

    root = args.data_root
    out_root = args.out or os.path.join(root, "feat_multi")
    layers = [int(x) for x in args.mert_layers.split(",")]

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["src"] = manifest["source"].astype(str).str.lower()
    else:
        manifest["src"] = manifest["label"].astype(str).str.lower()

    if args.split == "main":
        sel = []
        for src, grp in manifest.groupby("src"):
            sel.append(grp.sample(n=min(args.limit_per_class, len(grp)), random_state=42))
        sub = pd.concat(sel)
    else:
        direction = "forward" if args.split == "exp2_forward" else "reverse"
        train_ids, test_ids = load_exp2_split(root, direction)
        train_set, test_set = set(train_ids), set(test_ids)
        tr_df = manifest[manifest["track_id"].isin(train_set)]
        te_df = manifest[manifest["track_id"].isin(test_set)]
        sel = []
        for src, grp in tr_df.groupby("src"):
            sel.append(grp.sample(n=min(args.limit_per_class, len(grp)), random_state=42))
        for src, grp in te_df.groupby("src"):
            sel.append(grp.sample(n=min(args.limit_per_class, len(grp)), random_state=42))
        sub = pd.concat(sel)

    proc = Wav2Vec2FeatureExtractor.from_pretrained(args.mert_model)
    mert = AutoModel.from_pretrained(args.mert_model, trust_remote_code=True).to(args.device).eval()

    muq = None
    if not args.skip_muq:
        from muq import MuQ
        muq = MuQ.from_pretrained(args.muq_model).to(args.device).eval()

    for _, row in sub.iterrows():
        tid = row["track_id"]
        # 断点续跑：所有层（含 MuQ）都已存在则跳过
        missing = any(
            not os.path.exists(os.path.join(out_root, "mert_layers", str(l), f"{tid}.npy"))
            for l in layers
        )
        if muq is not None:
            missing = missing or not os.path.exists(os.path.join(out_root, "muq", f"{tid}.npy"))
        if not missing:
            continue
        if args.audio_dir:
            wav_path = os.path.join(args.audio_dir, f"{tid}.wav")
        else:
            wav = row.get("wav_path") if "wav_path" in manifest.columns else None
            wav_path = os.path.join(root, wav) if wav else os.path.join(root, "wav24k", f"{tid}.wav")
        if not os.path.exists(wav_path):
            print(f"[skip missing] {wav_path}")
            continue
        try:
            feats = extract_mert_layers(wav_path, mert, proc, layers, args.device)
            for l, v in feats.items():
                d = os.path.join(out_root, "mert_layers", str(l))
                os.makedirs(d, exist_ok=True)
                np.save(os.path.join(d, f"{tid}.npy"), v)
            if muq is not None:
                d = os.path.join(out_root, "muq")
                os.makedirs(d, exist_ok=True)
                np.save(os.path.join(d, f"{tid}.npy"), extract_muq(wav_path, muq, args.device))
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {tid}: {e}")

    print(f"done -> {out_root}")


if __name__ == "__main__":
    main()
