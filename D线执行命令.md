# D 线两条 future work 的执行命令

## 前置

- 脚本需在云上：`text_generalization_eval.py`、`exp5b_melody_ngram.py`（以及已更新的 `asr_text_extract.py`）。
- `whisper-large-v3` 已下载到 `/cloud/sonics/models/whisper-large-v3`（公平 ASR 已用它跑完）。

## 上传脚本（本地 PowerShell）

```powershell
cd "C:\Users\86138\Documents\ChatGPT\AI音乐检测"
powershell -ExecutionPolicy Bypass -File .\transfer_scripts.ps1 <主机IP或域名> -Port <端口>
```

脚本会把 `.py` 传到 `/cloud/sonics/`。

## 一、文本跨生成器验证

```bash
cd /cloud/sonics

# 小规模通路验证（每生成器 20 条、只扫前 10 个 shard）
python text_generalization_eval.py --data-root /cloud/sonics \
  --generators chirp_v2,chirp_v3,suno --max-per-generator 20 \
  --shards 0-9 --device cuda \
  --whisper-model /cloud/sonics/models/whisper-large-v3

# 放量（后台，每生成器 50 条、全 shard）
nohup python text_generalization_eval.py --data-root /cloud/sonics \
  --generators chirp_v2,chirp_v3,chirp_v3.5,suno,suno_v4 \
  --max-per-generator 50 --shards all --device cuda \
  --whisper-model /cloud/sonics/models/whisper-large-v3 \
  > text_gen.log 2>&1 &

tail -f text_gen.log
```

结果：`results/text_generalization.csv`（按生成器的 n / EER / AUC / mean_fake_prob）。

判定：低 EER = 该生成器的 AI 歌词风格被判为 fake（文本可迁移）；高 EER = 文本分支对该生成器失效。

## 二、旋律止损（Demucs + 音符 n-gram）

```bash
cd /cloud/sonics

# 独立 venv 继承现有环境，避免重装 torch 破坏 MERT 环境
python -m venv --system-site-packages .venv_demucs
source .venv_demucs/bin/activate
pip install demucs

# 止损式小规模（100/类，CREPE full + 人声分离）
python exp5b_melody_ngram.py --data-root /cloud/sonics \
  --n-per-class 100 --seeds 1 --crepe-model full --device cuda \
  --demucs --demucs-out /cloud/sonics/results/demucs
```

结果：`results/exp5b.csv`（EER / F1 / AUC）。

止损：test AUC < 0.6 记为阴性并停止，不跑全量 6000。

## 注意

- `text_generalization_eval.py` 会重新下载 ArtifactBench 的 parquet（`feat_ab` 里只有特征、没有音频）；`--shards` 和 `--max-per-generator` 用来控制规模。
- 歌词以中文为主时，给文本外推脚本加 `--language zh`。
- 首次运行 demucs 会下载 `htdemucs` 权重（约 80MB）；若卡住，检查到 `dl.fbaipublicfiles.com` 的网络。
