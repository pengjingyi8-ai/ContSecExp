# SpecTTTra 文献参考

本目录只记录**文献/公开模型卡中的引用数字**，不含本地 SpecTTTra 推理结果，也不构成受控基线。

## 文件

- `results.csv`：七列格式与 `results/baseline/results.csv` 一致；`split=SONICS_test` 表示 SONICS 论文官方测试集，**不是**本项目的冻结 test；`seed=NA`（文献未涉及本项目随机种子）；`eer`/`auc=NA` 表示原文未报告该指标；`f1` 取自 SONICS 论文 v4 Table 4（二分类 F1，阈值 0.5）。
- `overlap_counts.json`：本项目冻结 test 与 SONICS 原始 `split` 字段的重叠统计，由 `src/check_sonics_overlap.py` 生成。

## 出处（访问日期：2026-12-15）

- 论文：M. A. Rahman, Z. I. A. Hakim, N. H. Sarker, B. Paul, S. A. Fattah. *SONICS: Synthetic Or Not – Identifying Counterfeit Songs*. ICLR 2025. arXiv:2408.14080v4 (2025-02-25). Table 4 报于 SONICS 官方 test（含未见算法与未见歌手）；F1 为主指标，阈值 0.5；主表未报告 EER/AUC。
- 代码与权重：`https://github.com/awsaf49/sonics`（MIT）；`https://huggingface.co/awsaf49/sonics-spectttra-{alpha,beta,gamma}-{5s,120s}`（MIT）。
- 数据集：SONICS 共 97,164 首，官方切分 train 66,709 / valid 4,440 / test 26,015。

## 论文 v4 Table 4 引用值

| checkpoint | 输入 | F1 | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: |
| sonics-spectttra-alpha-5s | 5s | 0.80 | 0.71 | 0.92 |
| sonics-spectttra-beta-5s | 5s | 0.78 | 0.69 | 0.94 |
| sonics-spectttra-gamma-5s | 5s | 0.76 | 0.63 | 0.98 |
| sonics-spectttra-alpha-120s | 120s | 0.97 | 0.96 | 0.99 |
| sonics-spectttra-beta-120s | 120s | 0.92 | 0.86 | 0.99 |
| sonics-spectttra-gamma-120s | 120s | 0.88 | 0.79 | 0.99 |

HuggingFace 模型卡对 120s 三行的数值与论文一致；5s 三行存在差异：模型卡为 alpha-5s F1 0.78 / Sens 0.69 / Spec 0.94，beta-5s 0.78 / 0.69 / 0.94，gamma-5s 0.76 / 0.66 / 0.92。`results.csv` 采用论文 v4 数值；模型卡差异同时保留在上表说明中。

## 为什么不在本项目 test 上实跑

1. 按 SONICS 原始 `split` 字段与本项目 manifest 关联，冻结 test（1,189 条）中有 **847 条（71.2%）** 落在 SONICS 原 train/valid：原 train 795、原 valid 52、原 test 342。
2. 原 test 子集仅 342 条（real 154 / Suno 135 / Udio 53），且音频条件（本项目 matched 64kbps、24kHz）和输入粒度（公开权重为 5s 段模型，本项目为 30s 曲目级）不同，仍非受控对比。
3. 因此本目录不提供本地对比数字；引用仅用于背景定位，不作优劣或显著性声明。

复现重叠统计：

```powershell
python -m src.check_sonics_overlap --data-root D:/sonics --out results/spec_ttra_ref/overlap_counts.json
```
