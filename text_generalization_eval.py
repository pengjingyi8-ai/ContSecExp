#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 4 文本分支的跨生成器外推评测（方向性探索）。

问题：在 SONICS 上训练的「歌词文本」检测器，能否识别其它生成器的 AI 歌词？
方法：用 SONICS 官方歌词训练 text LR（real vs Suno/Udio），对 ArtifactBench 的
选定生成器音频做 Whisper 转写 -> BGE-M3 AutoModel 编码 -> 打分，以
「SONICS test real 歌词 vs 生成器 G 歌词」计算 EER/AUC。
低 EER = 该生成器歌词被判为 AI（文本风格可迁移），高 EER = 文本分支对该生成器失效。

注意：ArtifactBench 没有歌词列，转写来自 ASR，包含转写噪声；且 SONICS real 是
人类歌词、fake 是 AI 歌词，因此本实验测的是「AI 歌词风格」的跨生成器迁移。

用法（先小规模验证）：
  python text_generalization_eval.py --data-root /cloud/sonics \
    --generators chirp_v2,chirp_v3,chirp_v3.5,suno,suno_v4 \
    --max-per-generator 50 --shards all --device cuda
"""
import argparse
import io
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def load_audio_bytes(audio_bytes, sr=24000):
    import librosa
    import soundfile as sf
    y, srate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = librosa.resample(y, orig_sr=srate, target_sr=sr)
    n = sr * 30
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def transcribe(y_24k, processor, model, device, language):
    import librosa
    y16 = librosa.resample(y_24k, orig_sr=24000, target_sr=16000).astype("float32")
    inputs = processor(y16, sampling_rate=16000, return_tensors="pt")
    forced = processor.get_decoder_prompt_ids(language=language, task="transcribe")
    feats = inputs.input_features.to(device=device, dtype=model.dtype)
    with torch.no_grad():
        pred_ids = model.generate(feats,
                                  forced_decoder_ids=forced, max_new_tokens=256)
    return processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()


def bge_encode(texts, tok, model, device, max_len=512):
    embs = []
    for t in texts:
        t = (t or "").strip()
        if not t:
            embs.append(None)
            continue
        inputs = tok([t], padding=True, truncation=True, max_length=max_len,
                     return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
        h = out.last_hidden_state[0, 0]
        h = h / (h.norm() + 1e-8)
        embs.append(h.cpu().numpy().astype("float32"))
    return embs


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def parse_shards(spec, max_shards):
    if spec == "all":
        return list(range(max_shards))
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--repo", default="intrect/artifactbench")
    ap.add_argument("--shards", default="all")
    ap.add_argument("--max-shards", type=int, default=45)
    ap.add_argument("--generators",
                    default="chirp_v2,chirp_v3,chirp_v3.5,suno,suno_v4")
    ap.add_argument("--max-per-generator", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--whisper-model", default="openai/whisper-large-v3")
    ap.add_argument("--language", default="en")
    ap.add_argument("--bge-model", default="BAAI/bge-m3")
    args = ap.parse_args()

    root = args.data_root
    out_dir = args.out or os.path.join(root, "results")
    cache_root = os.path.join(root, "feat_text_gen")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_root, exist_ok=True)
    gens = [g.strip() for g in args.generators.split(",") if g.strip()]

    # SONICS 歌词与标签
    manifest = pd.read_csv(os.path.join(root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        manifest["src"] = manifest["source"].astype(str).str.lower()
    else:
        manifest["src"] = manifest["label"].astype(str).str.lower()
    manifest["y"] = manifest["src"].isin(["suno", "udio"]).astype(int)

    lyrics = pd.read_csv(os.path.join(root, "manifests", "lyrics_clean.csv"))
    tid2lyr = {}
    for _, r in lyrics.iterrows():
        v = r.get("lyrics_clean")
        tid2lyr[str(r["track_id"])] = "" if pd.isna(v) else str(v)

    tok = AutoTokenizer.from_pretrained(args.bge_model)
    bge = AutoModel.from_pretrained(args.bge_model).to(args.device).eval()

    sonics_cache = os.path.join(cache_root, "sonics_lyrics.npz")
    if os.path.exists(sonics_cache):
        d = np.load(sonics_cache, allow_pickle=True)
        sids = list(d["ids"])
        S = d["S"]
    else:
        sids = [t for t in manifest["track_id"] if t in tid2lyr]
        S = bge_encode([tid2lyr[t] for t in sids], tok, bge, args.device)
        keep = [i for i, e in enumerate(S) if e is not None]
        sids = [sids[i] for i in keep]
        S = np.stack([S[i] for i in keep])
        np.savez(sonics_cache, ids=np.array(sids), S=S)

    id2emb = dict(zip(sids, S))
    id2y = dict(zip(manifest["track_id"], manifest["y"]))

    train = set(load_split(root, "train.txt"))
    test = set(load_split(root, "test.txt"))
    Xtr = np.stack([id2emb[t] for t in train if t in id2emb])
    ytr = np.array([id2y[t] for t in train if t in id2emb])
    if len(np.unique(ytr)) < 2:
        raise SystemExit("SONICS train 歌词只有一类，无法训练 text LR")

    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=0)
    clf.fit(sc.transform(Xtr), ytr)

    real_te = [t for t in test if t in id2emb and id2y.get(t) == 0]
    if len(real_te) < 5:
        raise SystemExit("SONICS test real 歌词样本不足，无法作为负类参考")
    X_real = np.stack([id2emb[t] for t in real_te])
    real_s = clf.predict_proba(sc.transform(X_real))[:, 1]
    print(f"SONICS test real 平均 fake 概率: {real_s.mean():.4f} (n={len(X_real)})")

    # Whisper（transformers 后端，绕开 ctranslate2）
    whisper_dtype = torch.float16 if args.device != "cpu" else torch.float32
    processor = WhisperProcessor.from_pretrained(args.whisper_model)
    whisper = WhisperForConditionalGeneration.from_pretrained(
        args.whisper_model, torch_dtype=whisper_dtype).to(args.device).eval()

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    counts = {g: 0 for g in gens}
    rows = []
    for i in parse_shards(args.shards, args.max_shards):
        if all(counts[g] >= args.max_per_generator for g in gens):
            break
        fname = f"ai_tracks/shard_{i:03d}.parquet"
        try:
            path = hf_hub_download(repo_id=args.repo, filename=fname, repo_type="dataset")
        except Exception as e:  # noqa: BLE001
            print(f"[shard fail] {i}: {e}")
            continue
        df = pq.read_table(path).to_pandas()
        for _, row in df.iterrows():
            gen = str(row["generator"])
            if gen not in gens or counts[gen] >= args.max_per_generator:
                continue
            tid = str(row["track_id"])
            txt_p = os.path.join(cache_root, gen, f"{tid}.txt")
            os.makedirs(os.path.dirname(txt_p), exist_ok=True)
            if os.path.exists(txt_p):
                with open(txt_p, encoding="utf-8") as f:
                    text = f.read()
            else:
                try:
                    y = load_audio_bytes(row["audio_bytes"])
                    text = transcribe(y, processor, whisper, args.device, args.language)
                except Exception as e:  # noqa: BLE001
                    print(f"[asr fail] {gen}/{tid}: {e}")
                    continue
                with open(txt_p, "w", encoding="utf-8") as f:
                    f.write(text)
            counts[gen] += 1
            if not text:
                print(f"[empty asr] {gen}/{tid}")
            else:
                print(f"[ok] {gen}/{tid}")
            rows.append({"track_id": tid, "generator": gen, "text": text})
        print(f"[done shard] {i}")

    if not rows:
        raise SystemExit("没有转写出任何 ArtifactBench 歌词")

    by_gen = defaultdict(list)
    embs = bge_encode([r["text"] for r in rows], tok, bge, args.device)
    for r, emb in zip(rows, embs):
        if emb is not None:
            by_gen[r["generator"]].append(emb)

    out_rows = []
    for gen in gens:
        G = by_gen.get(gen, [])
        if len(G) < 5:
            continue
        Xg = np.stack(G)
        Xte = np.vstack([X_real, Xg])
        yte = np.concatenate([np.zeros(len(X_real)), np.ones(len(Xg))])
        s = clf.predict_proba(sc.transform(Xte))[:, 1]
        out_rows.append({
            "generator": gen,
            "n": int(len(Xg)),
            "eer": round(eer(yte, s), 4),
            "auc": round(float(roc_auc_score(yte, s)), 4),
            "mean_fake_prob": round(float(s[len(X_real):].mean()), 4),
        })

    pdf = pd.DataFrame(out_rows).sort_values("eer", ascending=False)
    print(pdf.to_string(index=False))
    out_csv = os.path.join(out_dir, "text_generalization.csv")
    pdf.to_csv(out_csv, index=False)
    print(f"written -> {out_csv}")


if __name__ == "__main__":
    main()
