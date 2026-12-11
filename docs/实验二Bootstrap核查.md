# 实验二 Bootstrap 核查

- 日期：2026-12-11
- 范围：`src/metrics.py::group_bootstrap` 与 `src/exp2.py::bootstrap_delta`
- 约束：只读取已有 scores，不重新训练、不重新划分数据
- 结论：未发现实现错误；重采样策略与配对结构合理；p 值为近似值，应以 CI 为主

---

## 1. 实现与重采样策略

### 1.1 单条件 CI（`group_bootstrap`）

- 指标口径：正类 = fake，负类 = real；Recall = TP/(TP+FN)（fake 检出率），Specificity = TN/(TN+FP)（real 拒绝率），Balanced Acc = 两者均值；F1/EER/AUC 的正类同为 fake。
- 在每一类内部按 group 重采样，组数等于该类唯一组数（有放回）。
- real 以 artist 为组，fake 以 id 为组。
- 每次重采样后重新计算 EER/F1/AUC；F1 的阈值固定为 val EER 阈值，不在 bootstrap 内重选。
- 丢弃缺少任一类的重采样；实际未出现。

### 1.2 ΔEER（`bootstrap_delta`）

- real test 400 条在两个条件间共享，因此 **real 组共享重采样**（同一批 real 索引同时用于 cross 和 same）。
- cross 与 same 的 fake 来自不同生成器，**fake 组分别独立重采样**。
- 阈值固定为 val EER 阈值；ΔEER = cross EER − same EER。
- `bootstrap_p` 为双侧符号 bootstrap 近似 p：`2 × min(P(Δ≤0), P(Δ≥0))`，并截断到 1。

### 1.3 组统计

| 条件 | real 样本/唯一组/最大组 | fake 样本/唯一组/组>1/最大组 |
| --- | --- | --- |
| forward cross | 400 / 400 / 1 | 386 / 321 / 65 / 2 |
| forward same | 400 / 400 / 1 | 403 / 279 / 124 / 2 |
| reverse cross | 400 / 400 / 1 | 403 / 279 / 124 / 2 |
| reverse same | 400 / 400 / 1 | 386 / 321 / 65 / 2 |

解释：

- real 的组与样本一一对应，real 侧 group bootstrap 等价于样本级重采样。
- fake 存在同 id 多段（最大 2 条），因此 fake 侧必须按 id 分组；样本级重采样会低估相关性。
- ΔEER 共享 real 是正确配对；若各自独立重采样 real，会削弱配对结构。

---

## 2. Bootstrap 种子稳定性

42/43/44 是 **bootstrap 重采样 seed**，不是模型训练 seed；模型只训练一次（LR 确定性），主结果用 seed=42，43/44 只检查 CI/p 的稳定性。

| 方向 | bootstrap seed | ΔEER 95% CI | ΔF1 95% CI | p（近似） |
| --- | ---: | --- | --- | ---: |
| forward | 42 | [0, 0.010052] | [-0.356517, -0.269837] | 0.296 |
| forward | 43 | [0, 0.010182] | [-0.357280, -0.272101] | 0.324 |
| forward | 44 | [0, 0.010182] | [-0.358304, -0.269767] | 0.278 |
| reverse | 42/43/44 | [0, 0] | ≈[-0.005, 0.005] | 1.000 |

结论：CI 与 p 随 seed 小幅波动，结论不变；forward 的 ΔEER CI 始终包含 0，reverse 始终为 0。

---

## 3. 重采样策略对比（ΔEER，forward）

| 策略 | ΔEER 95% CI | 均值 | p（近似） |
| --- | --- | ---: | ---: |
| 共享 real 的 group bootstrap（当前实现） | [0, 0.010052] | 0.003698 | 0.296 |
| real 独立重采样的 group bootstrap | [0, 0.010223] | 0.003518 | 0.296 |
| 样本级 bootstrap | [0, 0.010181] | 0.003580 | 0.280 |

reverse 在三种策略下均为 [0, 0]、p=1.000。

解释：

- real 组唯一，因此共享/独立 real 差别很小；但共享 real 更符合配对设计，保留为默认。
- group 与样本级结果接近，说明该结论对重采样策略不敏感；fake 组相关性未改变方向性结论。

---

## 4. 核查结论与注意

1. **未发现实现错误**：共享 real、fake 独立、阈值固定、按组重采样均符合设计。
2. **CI 与 p 的区分**：95% CI 是 1000 次分组百分位 bootstrap 区间，描述估计不确定性；`bootstrap_p = 2×min(P(Δ≤0), P(Δ≥0))` 是近似符号 bootstrap p，不是精确检验；Holm 校正基于该近似 p。报告应以 CI 为主，写“CI 包含 0 / 未观察到显著差异”，不要写“证明无差异”。
3. **seed 的作用**：42/43/44 只改变 bootstrap 重采样序列，不改变模型或分数；三组结果用于说明 CI/p 对重采样种子稳定，不是 multi-seed 模型方差。
4. **forward ΔEER 不显著**：CI [0, 0.0101]，p≈0.30；不能据此宣称跨生成器排序无落差，只能说未观察到显著差异。
5. **真正的风险在阈值**：AUC/EER 保持良好时，固定 val 阈值仍可造成 185 FN；应同时报告 Recall/Specificity/Balanced Accuracy。
6. **可复现**：`python -m src.exp2_analysis --config configs/exp2.yaml`，产物见 `results/exp2/bootstrap_audit.json` 与 `results/exp2/consistency_audit.json`。

---

## 5. 产物

- `results/exp2/bootstrap_audit.json`：组统计、种子稳定性、策略对比、检查项。
- `results/exp2/consistency_audit.json`：图表/CSV/正文的阈值、FN、分母与公式一致性校验。
- `results/exp2/metrics_extended.csv`：三种阈值下的 TP/FP/FN/TN、Recall/Specificity/Balanced Accuracy 与 CI。
- `results/exp2/figures/forward_score_distribution.png` / `.pdf`：Forward 分数分布。
