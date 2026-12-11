#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""共享评估工具：EER、阈值带 F1、替代阈值 F1、绝对 FP/FN。

供实验 1（以及其他实验）在 EER=0、基准饱和时改用更细口径。
"""
import numpy as np
from sklearn.metrics import f1_score, roc_curve


def eer_and_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(thr[i])


def f1_band(y_val, s_val, y_test, s_test, width=0.05):
    """阈值带 F1：val 上 EER 阈值 ±width 邻域，报 test F1 的区间。"""
    _, thr_eer = eer_and_threshold(y_val, s_val)
    thr_eer = min(max(thr_eer, 0.0), 1.0)
    f1s = []
    for t in (max(thr_eer - width, 0.0), thr_eer, min(thr_eer + width, 1.0)):
        pred = (s_test >= t).astype(int)
        f1s.append(float(f1_score(y_test, pred, zero_division=0)))
    return {"thr_eer": round(thr_eer, 4),
            "f1_eer": round(f1s[1], 4),
            "f1_band": [round(f1s[0], 4), round(f1s[2], 4)]}


def alternative_thresholds(y_val, s_val, y_test, s_test):
    """替代阈值：val 上 F1 最优阈值、Youden 阈值。"""
    fpr, tpr, thr = roc_curve(y_val, s_val)
    if len(thr) < 2:
        return {}
    best_i, best_f1 = 0, -1.0
    for i in range(len(thr)):
        f1 = f1_score(y_val, (s_val >= thr[i]).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_i = f1, i
    youden_i = int(np.argmax(tpr - fpr))
    out = {}
    for name, i in [("f1_opt", best_i), ("youden", youden_i)]:
        t = float(thr[i])
        out[name] = {
            "thr": round(t, 4),
            "f1_test": round(float(f1_score(y_test, (s_test >= t).astype(int), zero_division=0)), 4),
        }
    return out


def absolute_errors(y, s, thr):
    pred = (s >= thr).astype(int)
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"fp": fp, "fn": fn, "total": int(len(y))}
