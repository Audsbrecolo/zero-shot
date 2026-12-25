# V6-A 冻结特征探针

这是独立的开发集实验。入口为 `v6_probe.py`，不导入裁决、净化或 Agent 流程，不向 V5-C 注入分数，不更新模型。先在同一张图上比较两种扰动方式的区分能力。评分器只接触 RGB 像素，标签、来源、V5-C 入选情况只供评估。

## 安装和检查

使用独立环境，保留原来的 Qwen 环境。在项目根目录运行。GPU 用户应先安装支持本机显卡的 PyTorch。代码会在 CUDA 上执行矩阵运算，避免仅凭设备可见就开始跑任务。

```bash
python -m pip install -r requirements-v6-probe.txt
python -m unittest discover -s tests -p 'test_v6_probe.py' -v
python v6_probe.py --aegis AEGIS_V4.zip --check --out results/v6_check
```

第一次使用模型名称时需能访问 Hugging Face。也可以传入含 config.json 和 safetensors 权重的本地模型目录并加上 `--offline`。默认使用 facebook/dinov2-large。S/14 与 L/14 是不同实验条件，不能合并统计。每次正式运行都用新输出目录。

## 输入与运行

AEGIS 使用原包中固定的 120 张 pilot，不读取其他分组的图像，不执行 ZIP 里的脚本。校验索引、每张图的 SHA-256、唯一 ID 和重复文件。预检通过才进行推理。

```bash
python -u v6_probe.py --aegis AEGIS_V4.zip --model facebook/dinov2-small \
  --out results/v6_s14_pilot --variants original
python -u v6_probe.py --aegis AEGIS_V4.zip --model facebook/dinov2-large \
  --out results/v6_l14_pilot --variants original jpeg90 jpeg70 jpeg50 resize75
```

SciFigDetect 可用原批处理合并后的 summary.csv 作为清单。CSV 必须有 image 和 truth，支持 real、ai_generated、partial_ai。image 为相对路径。原图可以是目录或 ZIP，ZIP 内每个名字须唯一匹配。首次先加 `--check`，通过后去掉它执行。若压缩包内不是对应文件名，请指定实际的原图目录。没有原图时，旧报告不能替代图片。

```bash
python v6_probe.py --manifest results/night245_v5c/scifig125/summary.csv \
  --images run125.zip --out results/v6_s14_scifig --model facebook/dinov2-small --check
```

清单即使包含上次推理失败的行也会读入。已有 image_sha256 或 sha256 时检查原始文件，缺失时记录实测值。可另传 `--baseline old.csv` 按内容匹配历史合格证据数。该表要有 sha256 或 image_sha256，以及整数列 judge_eligible。非 ok 行跳过，未匹配的样本不参与历史分层，但计入新实验的总体指标。

## 计算约定

- 解码、EXIF 纠正、透明区域叠于白底。JPEG 采用 4:2:0 子采样，缩放采用 Pillow 双三次插值。每个降质条件从原图单独生成。
- RIGID 风格全图探针参考 [论文 §3.1 和附录 A](https://arxiv.org/abs/2405.20112)。本实现将 RGB 缩至 224×224，在 [0,1] 空间加标准差 0.05 的高斯噪声并裁剪。默认 seed=2026，在每个样本与条件上复用同一噪声场，避免引入与文件名、标签和输入顺序相关的随机差异。可以换种子复验。
- WaRPAD 风格探针参考 [论文 §3.2、实验设置与算法 1](https://papers.neurips.cc/paper_files/paper/2025/file/1d8f05e4da49a4e1e1b052a3046bceac-Paper-Conference.pdf)。默认缩至 896×896，切 4×4 个互不重叠的 224 像素方块。可用 `--grid 6` 切换至 1344。两层正交 Haar 去掉 LL2 后的重建等价于减去每个 4×4 块的均值。以 0.1 系数从原块减去高频重建，逐块比较，取所有块余弦相似度的均值。每块同权，包含空白块。
- 两个探针均按 ImageNet 均值和标准差归一化，取冻结的 DINOv2 最后一层 CLS。输出为 1 减相似度，越高表示扰动越敏感，方向预先固定，不按结果翻转，不代表概率。每批最多 8 对输入，显存不足可降低 `--batch-pairs`。
- 这是按论文独立实现的适配实验，插值、噪声、预处理和软件版本可能与原论文不同。局部相似度不能直接解释成篡改定位。

## 如何阅读结果

每个条件都有 predictions.jsonl（含从左至右、从上至下的分块相似度）、scores.csv 及 metrics.json。settings.json 保存环境和参数，inputs.json 用于核对清单。只有完整运行后才生成 complete.json。中断后请保留原目录用于排查，重跑另指定目录。

- 总体 AUROC 和 AP 均以伪造为正类，再分别比较整图伪造与真实、局部伪造与真实。缺任一类时返回 null。AP 必须结合正类比例看。AEGIS 的正类比例是 2/3。
- AEGIS 的总体 AUROC 和两种方法 AUROC 之差使用相同的 2000 次抽样，每次以原始 image_name 为单位有放回抽取 40 组，每组同时携带真、局部伪造、整体伪造三张，取百分位区间。分层仅作描述，不能直接推广到未知数据。
- 默认不从开发集选阈值。如有事前确定的阈值，可传 `--rigid-threshold` 或 `--warpad-threshold`，以大于等于阈值判为伪造，另报误报率和召回率。无阈值时不输出二分类准确率。
