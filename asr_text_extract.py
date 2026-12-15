#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ASR 对照：对失真音频用 faster-whisper 转写，再用 BGE-M3 编码文本特征。

目的：检验“文本稳健”是否在真实 ASR 设置下仍成立（官方歌词是理想上限）。
注意：BGE-M3 这里用 transformers AutoModel 的 CLS 池化 + L2 归一化，
与 feat_text（sentence-transformers）近似但不完全一致，仅作对照。

用法：
  python asr_text_extract.py --data-root /cloud/sonics --limit-per-class 50 --device cuda --distortion mp3_8
  # 公平 ASR（GPU 上绕开 ctranslate2/CUDA 冲突，用 transformers 自带 Whisper）：
  python asr_text_extract.py --data-root /cloud/sonics --limit-per-class 50 \
    --mode asr --distortion mp3_32 --whisper-model large-v3 --backend hf --device cuda
"""
import argparse
import hashlib
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def load_audio(path, sr=24000):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def distort(src, dist):
    if dist == "clean":
        return load_audio(src)
    if dist == "mp3_32":
        return distort_mp3(src, "32k")
    if dist == "mp3_8":
        return distort_mp3(src, "8k")
    if dist == "noise0db":
        y = load_audio(src)
        rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
        seed = int(hashlib.md5(src.encode()).hexdigest()[:8], 16)
        noise = np.random.default_rng(seed).normal(0.0, rms, len(y))
        return y + noise
    raise ValueError(dist)


def distort_mp3(src, bitrate):
    base = os.path.splitext(os.path.basename(src))[0]
    tmp = tempfile.mkdtemp(prefix="asr_")
    mp3 = os.path.join(tmp, f"{base}_{bitrate}.mp3")
    wav = os.path.join(tmp, f"{base}_{bitrate}.wav")
    subprocess.run(["ffmpeg", "-y", "-i", src, "-codec:a", "libmp3lame",
                    "-b:a", bitrate, mp3], check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-y", "-i", mp3, "-ar", "24000", "-ac", "1",
                    wav], check=True, capture_output=True)
    return load_audio(wav)


def transcribe(y_24k, whisper_model):
    import librosa
    y16 = librosa.resample(y_24k, orig_sr=24000, target_sr=16000).astype("float32")
    segments, _ = whisper_model.transcribe(y16, beam_size=5)
    return "".join(seg.text for seg in segments).strip()


def transcribe_hf(y_24k, processor, model, device, language):
    import librosa
    y16 = librosa.resample(y_24k, orig_sr=24000, target_sr=16000).astype("float32")
    inputs = processor(y16, sampling_rate=16000, return_tensors="pt")
    forced = processor.get_decoder_prompt_ids(language=language, task="transcribe")
    feats = inputs.input_features.to(device=device, dtype=model.dtype)
    with torch.no_grad():
        pred_ids = model.generate(feats,
                                  forced_decoder_ids=forced, max_new_tokens=256)
    return processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-per-class", type=int, default=0)
    ap.add_argument("--distortion", default="mp3_8")
    ap.add_argument("--whisper-model", default="large-v3")
    ap.add_argument("--whisper-device", default="cuda")
    ap.add_argument("--compute-type", default="auto")
    ap.add_argument("--backend", default="faster", choices=["faster", "hf"])
    ap.add_argument("--language", default="en")
    ap.add_argument("--bge-model", default="BAAI/bge-m3")
    ap.add_argument("--mode", default="asr", choices=["asr", "official"])
    args = ap.parse_args()

    root = args.data_root
    if args.mode == "official":
        out_root = args.out or os.path.join(root, "feat_text_auto")
    else:
        out_root = args.out or os.path.join(root, "feat_text_asr", args.distortion)
    os.makedirs(out_root, exist_ok=True)

    whisper = None
    lyrics_map = {}
    if args.mode == "asr":
        if args.backend == "hf":
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            whisper_name = args.whisper_model
            if "/" not in whisper_name:
                whisper_name = "openai/whisper-" + whisper_name
            whisper_dtype = torch.float16 if args.whisper_device != "cpu" else torch.float32
            whisper = (
                WhisperProcessor.from_pretrained(whisper_name),
                WhisperForConditionalGeneration.from_pretrained(
                    whisper_name, torch_dtype=whisper_dtype).to(args.whisper_device).eval(),
            )
        else:
            from faster_whisper import WhisperModel
            compute = args.compute_type
            if compute == "auto":
                compute = "float16" if args.whisper_device != "cpu" else "int8"
            whisper = WhisperModel(args.whisper_model, device=args.whisper_device, compute_type=compute)
    else:
        lyrics = pd.read_csv(os.path.join(root, "manifests", "lyrics_clean.csv"))
        lyrics_map = {
            str(r["track_id"]): ("" if pd.isna(r.get("lyrics_clean")) else str(r["lyrics_clean"]))
            for _, r in lyrics.iterrows()
        }
    tok = AutoTokenizer.from_pretrained(args.bge_model)
    bge = AutoModel.from_pretrained(args.bge_model).to(args.device).eval()

    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if args.limit_per_class > 0:
        if "source" in manifest.columns:
            manifest["src"] = manifest["source"].astype(str).str.lower()
        else:
            manifest["src"] = manifest["label"].astype(str).str.lower()
        sel = []
        for src, grp in manifest.groupby("src"):
            sel.append(grp.sample(n=min(args.limit_per_class, len(grp)), random_state=42))
        sub = pd.concat(sel)
    else:
        sub = manifest

    for _, row in sub.iterrows():
        tid = row["track_id"]
        out_p = os.path.join(out_root, f"{tid}.npy")
        if os.path.exists(out_p):
            continue
        try:
            if args.mode == "official":
                text = lyrics_map.get(tid, "")
                if not text.strip():
                    print(f"[empty lyrics] {tid}")
                    continue
            else:
                src_wav = os.path.join(root, "wav24k", f"{tid}.wav")
                if not os.path.exists(src_wav):
                    continue
                y = distort(src_wav, args.distortion)
                if args.backend == "hf":
                    text = transcribe_hf(y, whisper[0], whisper[1], args.whisper_device, args.language)
                else:
                    text = transcribe(y, whisper)
            if not text:
                print(f"[empty asr] {tid}")
                continue
            inputs = tok([text], padding=True, truncation=True, max_length=512,
                         return_tensors="pt")
            inputs = {k: v.to(args.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = bge(**inputs)
            h = out.last_hidden_state[0, 0]
            h = h / (h.norm() + 1e-8)
            np.save(out_p, h.cpu().numpy().astype("float32"))
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {tid}: {e}")
            continue
        print(f"[ok] {tid}")

    print(f"done -> {out_root}")


if __name__ == "__main__":
    main()
