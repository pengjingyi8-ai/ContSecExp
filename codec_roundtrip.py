#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""编解码往返实验：检验检测器是否依赖神经编解码伪影。

核心问题：真实曲过一遍神经编解码（EnCodec）往返后，MERT+LR 检测器会不会
把它当成 fake？若会，说明检测主要靠编解码伪影；若不会，说明还依赖其它信号。

用法：
  python codec_roundtrip.py --data-root /cloud/sonics --limit-per-class 100 --device cuda
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoProcessor, EncodecModel, Wav2Vec2FeatureExtractor


def load_audio(path, sr=24000):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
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


def encodec_roundtrip(y_24k, model, processor, device):
    inputs = processor(raw_audio=y_24k.astype("float32"), sampling_rate=24000,
                       return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    y_hat = out.audio_values if hasattr(out, "audio_values") else out[0]
    return y_hat.squeeze().cpu().numpy()


def dac_roundtrip(y_24k, model, device):
    x = torch.from_numpy(y_24k).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        enc = model.encode(x)
        z = enc[0] if isinstance(enc, (tuple, list)) else enc
        y_hat = model.decode(z)
    return y_hat.squeeze().cpu().numpy()


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def load_split(root, name):
    with open(os.path.join(root, "splits", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def fit_eval(feat_a, feat_b, train, test, seed=0):
    """A 类(label=0) vs B 类(label=1)，按冻结 split 训练，报 test EER/AUC。"""
    ids_a = [t for t in feat_a if t in train]
    ids_b = [t for t in feat_b if t in train]
    ids_a_te = [t for t in feat_a if t in test]
    ids_b_te = [t for t in feat_b if t in test]
    if not ids_a or not ids_b or not ids_a_te or not ids_b_te:
        return None
    Xtr = np.vstack([np.stack([feat_a[t] for t in ids_a]),
                     np.stack([feat_b[t] for t in ids_b])])
    ytr = np.concatenate([np.zeros(len(ids_a)), np.ones(len(ids_b))])
    Xte = np.vstack([np.stack([feat_a[t] for t in ids_a_te]),
                     np.stack([feat_b[t] for t in ids_b_te])])
    yte = np.concatenate([np.zeros(len(ids_a_te)), np.ones(len(ids_b_te))])
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    te_s = clf.predict_proba(sc.transform(Xte))[:, 1]
    return {"eer": round(eer(yte, te_s), 4),
            "auc": round(float(roc_auc_score(yte, te_s)), 4),
            "n_train": int(len(ytr)), "n_test": int(len(yte))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\SONICS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-per-class", type=int, default=100)
    ap.add_argument("--mert-model", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--encodec-model", default="facebook/encodec_24khz")
    ap.add_argument("--codec", default="encodec", choices=["encodec", "dac"])
    ap.add_argument("--dac-model", default="descript/dac_24khz")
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

    real = manifest[manifest["src"] == "real"]
    fake = manifest[manifest["src"].isin(["suno", "udio"])]
    real_sub = real.sample(n=min(args.limit_per_class, len(real)), random_state=42)
    fake_sub = fake.sample(n=min(args.limit_per_class, len(fake)), random_state=42)
    sub = pd.concat([real_sub, fake_sub])

    proc = Wav2Vec2FeatureExtractor.from_pretrained(args.mert_model)
    mert = AutoModel.from_pretrained(args.mert_model, trust_remote_code=True).to(args.device).eval()
    if args.codec == "dac":
        from dac import DAC
        codec = DAC.from_pretrained(args.dac_model).to(args.device).eval()
        enc_proc = None
    else:
        enc_proc = AutoProcessor.from_pretrained(args.encodec_model)
        codec = EncodecModel.from_pretrained(args.encodec_model).to(args.device).eval()

    train = set(load_split(root, "train.txt"))
    test = set(load_split(root, "test.txt"))

    feat_real, feat_coded, feat_fake = {}, {}, {}
    for _, row in sub.iterrows():
        tid = row["track_id"]
        wav = os.path.join(root, "wav24k", f"{tid}.wav")
        if not os.path.exists(wav):
            continue
        try:
            y = load_audio(wav)
            f = mert_mean(y, mert, proc, args.device)
        except Exception as e:  # noqa: BLE001
            print(f"[mert fail] {tid}: {e}")
            continue
        if row["src"] == "real":
            feat_real[tid] = f
            try:
                if args.codec == "dac":
                    y_c = dac_roundtrip(y, codec, args.device)
                else:
                    y_c = encodec_roundtrip(y, codec, enc_proc, args.device)
                feat_coded[tid] = mert_mean(y_c, mert, proc, args.device)
            except Exception as e:  # noqa: BLE001
                print(f"[codec fail] {tid}: {e}")
        else:
            feat_fake[tid] = f

    # 三个评估
    rv = fit_eval(feat_real, feat_fake, train, test)        # real vs fake（基线）
    cv = fit_eval(feat_coded, feat_fake, train, test)       # real_coded vs fake
    rc = fit_eval(feat_real, feat_coded, train, test)       # real vs real_coded（往返是否可检）

    # real-vs-fake 检测器对 real_coded 的打分（看是否偏向 fake）
    ids_r_tr = [t for t in feat_real if t in train]
    ids_f_tr = [t for t in feat_fake if t in train]
    Xtr = np.vstack([np.stack([feat_real[t] for t in ids_r_tr]),
                     np.stack([feat_fake[t] for t in ids_f_tr])])
    ytr = np.concatenate([np.zeros(len(ids_r_tr)), np.ones(len(ids_f_tr))])
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, alpha=1.0, random_state=0)
    clf.fit(sc.transform(Xtr), ytr)
    ids_c_te = [t for t in feat_coded if t in test]
    if ids_c_te:
        coded_score = clf.predict_proba(sc.transform(
            np.stack([feat_coded[t] for t in ids_c_te])))[:, 1].mean()
        real_score = clf.predict_proba(sc.transform(
            np.stack([feat_real[t] for t in ids_c_te])))[:, 1].mean()
    else:
        coded_score = real_score = float("nan")

    print("== 评估 ==")
    for name, r in [("real_vs_fake", rv), ("real_coded_vs_fake", cv),
                    ("real_vs_real_coded", rc)]:
        if r:
            print(f"{name}: EER={r['eer']} AUC={r['auc']} "
                  f"(n_train={r['n_train']}, n_test={r['n_test']})")
    print(f"real-vs-fake 检测器下，test 平均 fake 概率：")
    print(f"  real(clean)      = {round(real_score, 4)}")
    print(f"  real(编码往返后) = {round(coded_score, 4)}")

    out_csv = os.path.join(out_dir, "codec_roundtrip.csv")
    pd.DataFrame([rv, cv, rc]).to_csv(out_csv, index=False)
    print(f"written -> {out_csv}")


if __name__ == "__main__":
    main()
