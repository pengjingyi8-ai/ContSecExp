# ContSecExp

面向端到端 AI 生成整首歌检测的课程实验仓库。

当前内容：**A 组正式基线**（MERT mean 特征 + 逻辑回归）与 clean 敏感性；**实验 1 时序聚合**（mean / attention / LSTM）。实验 3/4/5、文本特征与 SpecTTTra 参考推理由其他成员负责，尚未加入本仓库。

## 目录

```text
configs/config.yaml        固定口径与路径（唯一事实来源）
configs/config.exp1_agg.yaml 实验1 聚合器配置
src/data.py                manifest / 冻结切分 / 特征加载
src/validation.py          防泄漏与覆盖率校验
src/metrics.py             EER / F1 / AUC 与 group bootstrap
src/baseline.py            正式基线 + clean 敏感性
src/exp1_aggregators.py    实验1 时序聚合（mean / attn / lstm）
docs/正式基线执行指南.md     执行口径、产物与验收
docs/实验1小结.md           实验1 结论与限制
results/baseline/          结果（运行后生成）
results/exp1_agg/          实验1 结果（运行后生成）
artifacts/baseline/        模型与 scaler（不进版本库）
artifacts/exp1_agg/        实验1 模型与帧缓存（不进版本库）
```

## 数据前置

数据不进入版本库，默认根目录 `D:/sonics`，可用 `SONICS_ROOT` 或 `--data-root` 覆盖。需要：

- `manifests/final_6000.csv`
- `splits/`、`splits_clean/`、`splits_clean_cons/`
- `feat_mean_64k/`（6000 个 1024 维 float32 npy）

## 运行

```powershell
pip install -r requirements.txt

# 正式基线与 clean 敏感性
python -m src.baseline --config configs/config.yaml

# 仅主基线
python -m src.baseline --config configs/config.yaml --skip-clean

# 独立核查（指标复算、阈值带、C 敏感性、clean 诊断、旧切分一致性）
python -m src.verify --config configs/config.yaml

# 实验1 时序聚合（默认跑满 3 切分 × 3 窗口 × 3 聚合器；注意：部分运行会覆盖对应切分的 CSV）
python -m src.exp1_aggregators --config configs/config.exp1_agg.yaml
```

## 产物

- `results/baseline/results.csv`：`experiment,seed,split,condition,eer,f1,auc`
- `results/baseline/details.csv`：逐条件 CI、绝对 FP/FN、ΔEER
- `results/baseline/scores_{variant}_42.csv`：`track_id,score`
- `results/baseline/run_metadata.json`：配置、版本、切分哈希、校验报告
- `results/baseline/verification.json`：独立复算、阈值带、C 敏感性、clean 诊断

## 规则

1. 只使用冻结切分，不自行重切。
2. 阈值只来自 val；test 只评测一次。
3. C 固定为 1.0，clean 敏感性不重选。
4. 不把 near-0 EER 解释为“纯内容检测”；来源指纹与残余 shortcut 写入 limitations。

## 许可

SONICS 数据集 CC-BY-NC-4.0（仅研究用途）；MERT 为 CC-BY-NC；代码许可随各来源仓库。原始音频不随本仓库分发。
