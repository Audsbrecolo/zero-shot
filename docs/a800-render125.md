# 在 A800 上重跑 125 张科学图像

默认使用[主动补证自净化 V4](active-purification.md)。查看该文档了解标准反馈对照、补证状态和配对评估方法。

目标分支为 `scitifical_image`，入口仍为 `render_four`。使用上一次的 `run125.zip` 原图包。仓库不包含这批输入、模型权重或服务器日志。先确认自己处于原克隆目录，`git pull --ff-only` 遇到冲突时会停止，不要重置本地工作。

```bash
cd ~/zero-shot-new
git branch --show-current
git pull --ff-only origin scitifical_image
python -m pip install -r requirements-render-four.txt
bash run_a800.sh setup && bash run_a800.sh check && bash run_a800.sh start
```

原容器已经安装这些 Python 依赖时，可跳过 pip 命令。保留已验证可用的 PyTorch、torchvision、CUDA 和模型缓存。已有完整模型缓存且外网慢时，可在启动前执行 `export HF_HUB_OFFLINE=1`。权重在特定目录时可用 `export RENDER_MODEL=/path/to/model`。归档在别处时设置 `export RUN125_ZIP=/path/to/run125.zip`。每次启动、查看和续跑时用相同路径。

- `setup` 先检查 Tesseract、eng 语言包和实际 PNG 识别调用。缺失时用 conda-forge 将 Tesseract 安装到用户独立环境 `~/.local/share/zero-shot-ocr`，不替换推理环境的 Python。需要相应下载权限。已有系统 OCR 的机器无需安装。没有 conda 时可加载集群的 Tesseract 模块，也可用 `RENDER_OCR_PREFIX` 指定已有的独立安装前缀。可用 `TESSDATA_PREFIX` 指向含 eng.traineddata 的目录。
- `check` 校验原包清单及图片摘要，准备 63 和 62 张两组输入，检查依赖和 CUDA，运行不加载大模型的回归测试。它不会进行推理。
- `start` 再检查输入和运行环境，在后台启动原来的分组程序，最多使用两张可见 GPU。默认输出目录是 `results/render125_v4`，保留之前的 V1、V2 和 V3 目录。不要在命令外再套 nohup 或重复提交。启动 PID 仅表示已提交，实际状态以日志为准。
- 如果只能在无 OCR 环境做消融，可显式使用 `ALLOW_NO_OCR=1 RENDER_OUT="$PWD/results/render125_without_ocr" bash run_a800.sh start`。文字证据可能缺失，请分开统计。不要把它当成有 OCR 的正式结果。

## 进度与续跑

```bash
cd ~/zero-shot-new
bash run_a800.sh status
tail -n 20 results/render125_v4/part{0,1}.log
```

同一输出目录使用文件锁。正常中断且没有进程后，在相同环境重新执行 `bash run_a800.sh start`。代码、模型标识、参数和 OCR 环境标识都参与断点校验。重启时分组汇总表按已保存报告逐行重建，短时间内计数可能降低。旧代码的断点不会作为新版结论复用。权重或工具内容在同一路径被替换时也应改用新的 `RENDER_OUT`。

## 区分主裁决与强制二分类

先看 `results/render125_v4/metrics.csv` 和 `summary.csv`。主裁决可弃判，报告 decided、uncertain、errors 和 accuracy_decided。区分分组中的 all_ai、all_real。binary_accuracy_completed 只统计已完成图。主裁决全弃判时准确率无分母。

| summary.csv 新字段 | 用法 |
| --- | --- |
| instrument_score、instrument_groups | 各工具组等权合成的实验性方向分和有效组数。正值偏 AI，负值偏真实，空值无可用量 |
| primary_tool_votes、previous_screen | 按旧口径统计的数值弱票数和过滤分，作为诊断 |
| render_judge、judge_eligible、judge_focus | 裁决模式、复测后合格条数、定向复查 ID |
| judge_score、judge_proposal、judge_level | 新版融合方向分、模型初判、接受层级。与 label 对照检查是否采纳 |
| judge_failed、judge_reward | 未通过的定案条件及检查通过比例。缺少有效审查时分数留空 |
| decision_outcome | 主裁决接受、证据不足、冲突、复核失败等原因 |
| format_degraded | 为 1 时检查 format_notes 及 rejected 目录。允许继续的格式缺失也会被记录 |
| purification_mode、supplement_calls、feedback_resolved | 自净化类型、主动补测次数、补测反馈中脱离存疑的次数 |
| purification_rounds | 已执行的复核轮数。第 0 轮为初审，最多追加两轮反馈，关键冲突可定向复查 |
| checkpoint_dir | 相对各自 part0 或 part1 的检查点路径。合并表中 report 与 evidence_file 则相对总输出目录 |
| binary_basis | primary 沿用主裁决。measurement_screen 在主裁决弃判后单独按工具分二选一。context_after_abstention 给模型提供工具上下文。forced_after_abstention 表示缺少可用工具上下文 |

## 工具参与裁决的规则

默认启用[主动裁决 Agent v3](render-judge-v3.md)。有可展示的依据时，裁决模型先提出两种解释和复查对象，后检查可比性、反证、替代解释与引用。

1. 数值由程序计算。记录每组柱数减去图例色块数，逐像素全等必须满足相同像素数等于总数且最大差为零。模型只能核验分组、遮挡、字体及分割前提。已识别的矛盾陈述保留在 raw_review，标记 numeric_conflict 并重新核验。文本冲突识别只覆盖已实现的表达方式。裁剪图顺序通过提示单独提供，画布不印字。
2. 对原图重复图形距离和直边波动分别记原值 x。用同图缩放至 75%、缩放至 73% 再以质量 80 压缩的测量 b，计算 (2x − b)/(2x + b)。固定使用两倍变化作为敏感性参照，未根据这 125 张图的标签拟合。两种对照方向冲突、近白归一后方向不稳时置为中性，基准缺失或退化时留空。方向一致时取绝对值较小的一项。JPEG 90 与 fixed40 仅作额外诊断。柱数差异按不相等的组占比乘以分割一致率，要求至少两个图例色块及过半分割结果一致。
3. 复测在 85% 尺度重新计算，并对重复图形逐象限移除重算。每组最多一票。被剔除和明确质疑的重复图形不能成为主裁决依据。复测通过且经裁决员核验的独立单组重复性仅作初筛倾向，请单列统计。边缘、底层痕迹均不能单独定案。
4. 强制二分类在弃判后单列。局部读不清时允许保留整图数值对照，排除工具反驳、已证伪、定位和事实冲突以及重复来源。无方向或存在阻断冲突时另请模型二选一。分数为零或缺失不视为真实。
5. 全程使用冻结模型，禁用角色 LoRA，不加载训练样本，不按文件名、真值或跨图片统计投票。规则在先前实验分析基础上提出，这批图用于方法开发。泛化评估需要另选未参与设计的图号和生成器。

## 核对证据和奖励

每个分组的 `reports` 目录保留逐图 JSON 和 evidence.jsonl。检查点按图片与配置隔离，每步独立写入。四个 agent_*.json 包含各自检查摘要、候选和定位信息，零候选也写。每轮 purification_round_*.json 含 history、decisions、fact_rewards、anomaly_rewards、source_rewards、instrument_scores 和反馈。fact_rewards 表示事实复核分。anomaly_rewards 为可量化异常方向的正部分，不适用时为空。source_rewards 表示当轮已满足归因核验的奖励，暂定弱票可为零。instrument_scores 是带符号的原始工具分。history 只含该轮真正复核的条目，分数字典包含本轮结束时全部候选的最新值。没有候选时不会虚构复核轮次。

格式错误会重问，批量复查失败后拆分重试，单项失败标记不可用。格式异常原文只保存在本地 rejected 目录，不会用作有效回复。原文可能包含图片中的敏感文字，分享前请检查。模型加载、网络、硬件和磁盘异常仍会报告失败。以下命令在结果生成后检查一张图。

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path("results/render125_v4/part0/reports/022.png.json")
r = json.loads(p.read_text(encoding="utf-8"))
print(r["verdict"], r["binary_comparison"])
print(r["decision"]["adaptive"].get("fusion"), r["decision"]["reward"])
for step in r["purification"]["rounds"]:
    print(step["round"], step["fact_rewards"], step["anomaly_rewards"], step["source_rewards"])
PY
```

## 单独复算工具规则

用旧输出目录或本次原始实验 ZIP 复算初始工具信号，无需 GPU。先逐图固定预测，最后读取汇总表真值。这里不执行视觉复核、相关性合并、冲突排除或最终裁决，故应与端到端结果分开报告。可选 CSV 文件需要使用新文件名。

```bash
python replay_render_tools.py results/render125_v4 --compare --csv results/compare_v4.csv
```

加 `--compare` 后会读取已经完成的主裁决与二选一，在同一批图上分别统计纠正、改错、转弃判和补判。按真实、AI、总体分别输出。CSV 可按 judge_level 筛出单组初筛、多组佐证和强证据。缺少输出单独列出。
