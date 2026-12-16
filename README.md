# 实验三：鲁棒性评测（失真矩阵）

分支：`pjy/exp3`。本目录只包含实验三的交付：失真特征提取脚本、固定检测器评估脚本、配置、结果与报告。实验一/二/四/五不在本分支范围。

## 0. 一句话结论

在冻结 test（1189 条）上固定检测器（MERT mean + LR，阈值仅取自干净 val），**轻压缩（MP3 128/64k）与保持音高的时间伸缩 ±10% 几乎无衰减（ΔEER=0），而 8kHz 往返、8kbps、0dB 噪声使 EER 升到 0.37/0.38/0.42、AUC 降到 0.6–0.68**；重采样变速（改音高）表现为分数整体下移（AUC 仍≈0.996–0.999 但固定阈值 F1 崩塌），与实验二「排序保持、阈值失配」同型。

## 1. 目录

```text
configs/exp3.yaml          条件列表 + 数据路径 + 评测口径（唯一事实来源）
exp3_extract_batch.py      失真合成 + MERT 特征批量提取（--ids-file 可只提 test，支持断点续跑）
src/exp3_eval.py           固定检测器评估（train 训练、val 定阈值、test 逐条件评测）
src/{baseline,data,metrics,validation}.py   评估脚本复用的工具模块
docs/实验三结果.md         完整结果报告（口径、主表、CI、判定、限制）
results/exp3/results.csv   规范结果：experiment,seed,split,condition,eer,f1,auc
results/exp3/details.csv   逐条件明细：TP/FP/FN/TN、EER/F1/AUC 及 95% CI、ΔEER/ΔF1/ΔAUC
results/exp3/run_metadata.json  运行元数据（阈值、split 哈希、库版本）
```

## 2. 数据前置

数据不进入版本库；设数据根 `$SONICS`（或 `--data-root`），需要：

- `manifests/final_6000.csv`
- `splits/{train,val,test}.txt`
- `feat_mean_64k/<track_id>.npy`（clean 条件，官方缓存）
- `matched_mp3_64/<track_id>.mp3`（失真输入；至少 test 切 1189 个）
- `feat_dist/<condition>/<track_id>.npy`（失真特征，由提取脚本生成）

MERT 模型：`m-a-p/MERT-v1-330M`（约 1.4GB）。本实验用 transform `AutoModel.from_pretrained(..., trust_remote_code=True)` 本地加载；MERT 自定义建模代码还依赖 `nnAudio`（可以 `pip install --target` 单独装）。

## 3. 运行环境（本次实际）

- Python 3.10；torch 2.1.2+cu121；transformers 4.27.0；huggingface_hub 0.36.2；librosa 0.11.0；scikit-learn 1.7.2；numpy 1.24.4；pandas 2.3.3；scipy 1.15.3
- GPU：RTX 3090（批量 4，约 0.31 s/条 含失真+前向）
- ffmpeg：本次用的是静态二进制（imageio-ffmpeg 包内自带，含 libmp3lame）；系统 ffmpeg 亦可
- 不需要 retrain MERT；不微调任何模型

## 4. 复现

```bash
# 1) 失真特征（11 个条件 × test 1189 条，约 1 小时）
python exp3_extract_batch.py \
  --data-root "$SONICS" --ids-file "$SONICS/splits/test.txt" --out "$SONICS/feat_dist" \
  --mert-model <MERT 本地快照路径> \
  --ffmpeg-bin <ffmpeg 路径> --batch-size 4

# 2) 评估（只读特征，不重提）
python -m src.exp3_eval --config configs/exp3.yaml --data-root "$SONICS"
```

说明：clean 条件用官方 `feat_mean_64k`；`clean_pipeline` 是同管线重提的干净对照（用于排除解码路径差异，见报告 §5）；失真条件目录与 `configs/exp3.yaml` 的 `conditions` 一一对应。

## 5. 条件（12 个）

- **任务书 spec 四失真**：`mp3_128`、`mp3_64`、`resample8k`（24k→8k→24k 往返）、变速 ±10%：保持音高的时间伸缩 `speed_up/speed_down` + 改变音高的重采样变速 `speed_pitch_up/speed_pitch_down`
- **交接文档有效失真**：`mp3_32`、`mp3_8`、`noise0db`
- **对照**：`clean`（官方缓存）、`clean_pipeline`（同管线）

## 6. 结果摘要（test，n=1189，阈值 3.040191 固定）

| 条件 | FP | FN | EER | F1 | AUC | ΔEER |
|---|---:|---:|---:|---:|---:|---:|
| clean（官方） | 0 | 1 | 0.0000 | 0.9994 | 1.0000 | — |
| clean_pipeline | 0 | 4 | 0.0000 | 0.9975 | 1.0000 | 0.0000 |
| mp3_128 | 0 | 4 | 0.0000 | 0.9975 | 1.0000 | 0.0000 |
| mp3_64 | 0 | 4 | 0.0000 | 0.9975 | 1.0000 | 0.0000 |
| mp3_32 | 0 | 9 | 0.0025 | 0.9943 | 0.99999 | 0.0025 |
| mp3_8 | 1 | 774 | 0.3807 | 0.0373 | 0.6513 | 0.3807 |
| resample8k | 1 | 783 | 0.3650 | 0.0151 | 0.6811 | 0.3650 |
| speed_up（时间伸缩 +10%） | 0 | 4 | 0.0000 | 0.9975 | 1.0000 | 0.0000 |
| speed_down（时间伸缩 −10%） | 0 | 4 | 0.0000 | 0.9975 | 1.0000 | 0.0000 |
| speed_pitch_up（重采样变速 +10%） | 0 | 786 | 0.0327 | 0.0076 | 0.9960 | 0.0327 |
| speed_pitch_down（重采样变速 −10%） | 1 | 92 | 0.0057 | 0.9375 | 0.9990 | 0.0057 |
| noise0db | 0 | 789 | 0.4248 | 0.0000 | 0.5937 | 0.4248 |

完整 CI、判定与限制见 [docs/实验三结果.md](docs/实验三结果.md)。

## 7. 与团队文档的关系

- 本实验回答《实验方案流程与指导》实验 3：衰减小的操作（轻压缩、时间伸缩）对应稳健信号；衰减大的操作（8kHz 往返、强压缩、加噪）说明检测器依赖脆弱编解码级伪影；结果为实验 4 的融合对照提供条件。
- 与《实验汇报与交接》一致：mp3_32 打不坏声学、有效失真为 mp3_8/noise0db；clean 固定检测器结果与《正式基线结果》一致（EER 0、FN=1、阈值 3.040191）。
- 新增发现：**重采样变速（改音高）比时间伸缩（保持音高）伤害大得多**，且表现为阈值迁移型衰减。

## 8. 限制（详见报告 §5）

1. 同管线重提与官方 clean 特征有微小解码差（cos≈0.96），已用 `clean_pipeline` 对照证明对结论无影响（额外 +3 FN，EER/AUC 不变）。
2. EER=0 的条件为天花板效应，须结合 FP/FN 与 F1 看。
3. 单 seed（LR 确定性，不虚构方差）；失真为合成链，非真实平台转码；只评 test。
4. `speed_pitch_*` 会改变时长（尾部有静音补齐/截断），是重采样变速实现的固有影响。
