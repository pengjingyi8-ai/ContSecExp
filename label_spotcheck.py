#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""real 标签噪声抽查：自动抽样生成待核对清单，并汇总错误率。

用法：
  python label_spotcheck.py make  --data-root D:\\sonics --out D:\\sonics\\results
  python label_spotcheck.py score --sample D:\\sonics\\results\\label_spotcheck_sample.csv
"""
import argparse
import os

import pandas as pd


def _to_bool(s):
    return s.astype(str).str.lower().str.strip().isin(["true", "1", "1.0", "yes"])


def make_sample(data_root, out_dir, seed, n_mismatch, n_control):
    manifest = pd.read_csv(os.path.join(data_root, "manifests", "final_6000.csv"))
    manifest["track_id"] = manifest["track_id"].astype(str)
    if "source" in manifest.columns:
        real = manifest[manifest["source"].astype(str).str.lower() == "real"].copy()
    else:
        real = manifest[manifest["label"].astype(str).str.lower() == "real"].copy()

    real["_am"] = _to_bool(real["artist_match"])
    real["_tm"] = _to_bool(real["title_match"])
    mismatch = real[~real["_am"] | ~real["_tm"]]
    control = real[real["_am"] & real["_tm"]]

    n_m = min(n_mismatch, len(mismatch))
    n_c = min(n_control, len(control))
    if n_m > 0:
        sel_m = mismatch.sample(n=n_m, random_state=seed).assign(group="mismatch")
    else:
        sel_m = mismatch.iloc[0:0].assign(group="mismatch")
    if n_c > 0:
        sel_c = control.sample(n=n_c, random_state=seed).assign(group="control")
    else:
        sel_c = control.iloc[0:0].assign(group="control")

    cols = ["track_id", "artist"]
    if "title" in real.columns:
        cols.append("title")
    cols += ["youtube_id", "artist_match", "title_match", "group"]

    out = pd.concat([sel_m, sel_c])[cols].copy()
    out["verdict"] = ""
    out["note"] = ""

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "label_spotcheck_sample.csv")
    out.to_csv(path, index=False)
    print(f"sampled mismatch={len(sel_m)} control={len(sel_c)} -> {path}")
    print("核对后把 verdict 填为 correct 或 incorrect，再运行 score 模式")


def score_sample(sample_path):
    df = pd.read_csv(sample_path)
    df["v"] = df["verdict"].astype(str).str.lower().str.strip()
    df = df[df["v"].isin(["correct", "incorrect"])]
    if df.empty:
        print("尚未填写 verdict，先人工核对")
        return
    df["err"] = (df["v"] == "incorrect").astype(int)
    summary = df.groupby("group").agg(n=("err", "size"), errors=("err", "sum"))
    summary["error_rate"] = (summary["errors"] / summary["n"]).round(4)
    print(summary)
    out = os.path.splitext(sample_path)[0] + "_summary.csv"
    summary.to_csv(out)
    print(f"summary -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    mk = sub.add_parser("make")
    mk.add_argument("--data-root", default=r"D:\SONICS")
    mk.add_argument("--out", default=None)
    mk.add_argument("--seed", type=int, default=42)
    mk.add_argument("--n-mismatch", type=int, default=100)
    mk.add_argument("--n-control", type=int, default=50)

    sc = sub.add_parser("score")
    sc.add_argument("--sample", required=True)

    args = ap.parse_args()
    if args.cmd == "make":
        out_dir = args.out or os.path.join(args.data_root, "results")
        make_sample(args.data_root, out_dir, args.seed,
                    args.n_mismatch, args.n_control)
    else:
        score_sample(args.sample)


if __name__ == "__main__":
    main()
