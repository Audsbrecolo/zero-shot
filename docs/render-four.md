# 在本地 GPU 上跑四个零样本取证 Agent

策略名为 `render_four`。图像先经过像素测量，随后四个角色分别检查同一张图，最后逐条盲读、复核并裁决。角色共享冻结的 Qwen3-VL-8B-Instruct。推理不读取真假标签、文件名、其他图片或历史样本，不使用角色 LoRA，也不会用奖励更新权重。

已有原图包时请参阅 [A800 双卡启动、数值取证与奖励分数](a800-render125.md)。

## 先确认 5090 环境

在仓库根目录执行。使用 Python 3.11 或 3.12，预先安装适配本机 GPU 和驱动的 CUDA 版 PyTorch 与配套 torchvision。默认 OCR 需要 PATH 中的 Tesseract 和英文语言包。缺少 OCR 会使依赖文字的工具失去读数，请查看报告中的 warnings。

```bash
python -m pip install -r requirements-render-four.txt
python -c "import torch, torchvision; print(torch.cuda.get_device_name(0), torch.version.cuda, (torch.ones(2,device='cuda')+1).tolist())"
tesseract --list-langs
python -m unittest discover -s tests -p "test_render_four.py" -v
```

第一条安装命令复用项目的本地推理、图表、连接、文字和面板依赖。CUDA 检查应打印设备名称和计算结果，语言列表应包含 eng。最后一条用脚本模拟模型回复，可离线验证取证、保存和恢复。

## 单图试跑

下面使用仓库里的一张原图。首次加载需要可访问模型权重。如果已经下载到本地，在命令末尾追加 `--model "/实际路径/Qwen3-VL-8B-Instruct"`。本地入口使用当前可见的第一个 CUDA 设备，四个角色顺序复用模型。

```bash
python detect.py "real/experiment figure/2407.17115_fig1.png" --backend local --decision enhanced --policy render_four --show-evidence --out results/smoke/figure.json
```

查看 `results/smoke/figure.json` 和 `results/smoke/figure.evidence.jsonl`。这张原图在原始测量环境有 66 个可比区域，Q10×1000 约 0.02053，边缘波动中位数为 0。数值仅用于检查读数，OpenCV、浮点运算及重编码可能造成微小差异。主裁决允许输出 uncertain。

## 批量检测与续跑

将命令中的 `images` 替换为图片目录。程序递归扫描该目录并保留相对路径。要复测原来的 125 张图，请指定包含这批原文件的目录，检查启动时打印的图片数。仅克隆本分支不会得到整批图片。

```bash
python batch_detect.py "images" --backend local --decision enhanced --policy render_four --output-dir results/render_four
```

- **续跑**时保持图片、参数、代码和输出目录一致，执行原命令。恢复时会校验断点链，整图完成后可以跳过模型加载并重新导出报告。不要让两个进程同时写同一目录。
- **重跑**时可以换一个输出目录，或加 `--fresh` 保留旧断点并从头执行。模型权重或工具环境在同一路径下发生改变时也应重新运行。
- **强制二选一**可选加 `--binary`，结果单列在 binary_label 和 binary_basis。主裁决 label 和弃判记录保留。不同设置请使用不同输出目录。
- **故障排查**先查看 summary.csv 的 status 和 error。出现失败时批次继续，结束后返回非零退出码。重启批次时汇总表会根据已完成报告逐行重建。
- [主动补证自净化 V4](active-purification.md) 默认先核验第 0 轮，再对存疑项最多反馈两轮。增强裁决可为关键冲突追加第 3 轮。没有待查项或复核没有新信息时提前结束。

## 四个 Agent 如何分工

| 报告内部键 | 角色 | 实际检查 |
| --- | --- | --- |
| encoding | 科学逻辑一致性 | 轴、单位、印刷数值、标记和图例，结合面板对应、图标语义与留白检查 |
| connections | 几何与拓扑一致性 | 曲线、箭头端点、连接路径、节点及重复结构，排查交叉、遮挡和省略 |
| notation | 渲染一致性 | 无需 OCR 的小图形匹配与直边统计，再用 OCR 字形、排版和局部图核查可比性 |
| generation_trace | 底层生成痕迹 | 避开已定位的文字和绘图元素，检测噪声残差、频谱、自相关、移位稳定性和低纹理块 RGB 离散程度 |

四个角色都执行，即使没有候选也记录检查摘要。面板工具由第一个角色调用。生成痕迹仅作辅助。单图可按项目的 AEROBLADE 说明另行安装依赖并加 `--aeroblade` 测量重建误差，默认不加载自编码器。

### 四个专家怎样自主观察

单图报告中的 `skill_version` 为 `four-observe-v1` 时，四个专家使用 [render_four.py](../science_image/render_four.py) 中的新版提示词。程序依然先测量。专家看到全图、局部、测量摘要，以及最多 12 条供去重的工具位置索引。程序不再额外附上这批候选的 `finding` 原句。测量摘要仍可能提示异常，因此这属于工具辅助观察，不能视作盲读。完整工具候选仍进入后续复查。

| 专家 | 在图中自行选择的检查 | 什么情况会削弱疑点 |
| --- | --- | --- |
| 科学逻辑 | 用相邻刻度建立映射，用另一刻度或标记检验。无轴时看图例或放大框能否对应原区域 | 系列用右轴，或不同面板的比例尺不同 |
| 几何拓扑 | 从两端追踪同一条线，找出读法开始分歧的位置，再比同类端点 | 缺口与其他虚线的节距相符，或正好被标签遮住 |
| 渲染 | 先辨认字符和样式，再与同字或同行清晰笔画对照 | 上下标、字号或切框不同，或相邻文字也有同样压缩痕迹 |
| 底层痕迹 | 沿疑似边界比较两侧，再查同材质邻区。若有移位读数则交叉核对 | 周期随网格或规则纹理延续。所有发现只标 `neutral` |

正常对照和无法核实的限制写在 `checked`。有新线索时，`finding` 写对象、参照和实际差异，`alternative` 写普通解释及能区分两种解释的细节。没有新线索可以提交空数组。每页建议最多两条，其他独立线索通过 `has_more` 续页。原来的解析、复核、融合和裁决规则保持不变。

### 如何核实改动效果

1. 先运行 `python -m unittest discover -s tests -p 'test_render_skills.py' -v`。这只验证提示词传递、字段隔离和候选保留，模型回复由脚本模拟。
2. 用相同模型、解码设置、OCR、工具与裁决参数，对旧版和新版分别使用独立输出目录。固定 SciFigDetect 125 张和 AEGIS 120 张开发集，按图像哈希配对。单列两版失败数和缺失样本，效果比较只用双方均成功的图，分数据集报告。
3. 隐去版本和真假标签，逐图核对专家发现。检查能否定位、参照是否可比、普通解释能否成立、是否复述了工具。无 `origin_fact` 只能标记候选来自专家，不能自动算作独立发现。按角色统计有独立可核实发现的图片占比和无效摘要数。
4. 分开比较主裁决覆盖率、已裁决准确率、真实图误报数与弃权数，以及强制二分类的平衡准确率和误报率。记录每图调用次数和耗时。候选增多或弃权减少单独都不能说明准确率上升。

## 读懂渲染结果

- 在同图上提取灰度小于 160 的八连通区域，按长宽、面积和填充率筛选，最多等间隔抽取 1600 个。保留本部件和浅灰边缘，屏蔽相邻深色笔画，归一到 16×16。宽、高比分别不超过 1.12，排除自身后找最大正余弦相似度。
- 每个可比区域记录一次最近邻。距离为 1 减相似度，Q10 是这些距离的第 10 百分位，`repeat_score_x1000` 展示其 1000 倍。越大表示相似图形之间仍有较大差异。少于 10 个可比区域时得分为空，已有配对仍然保存。两处等尺寸时另记未缩放原始灰度的相同像素数、平均绝对差和最大差。不同尺寸时 raw_gray 为空。
- 在水平和竖直边界上，收集同号、绝对值至少 30 的跨边灰度差。连续每 24 个位置为一个不重叠窗口。edge_std 是各窗口标准差的中位数，无有效窗口时为空。0 是有效测量。
- controls 保存近白统一、缩放到 75%、JPEG 质量 90、缩放到 73% 后 JPEG 质量 80 的单独统计和计数。fixed40 以固定种子抽取 40 个区域，最多重复 32 次，有效至少 16 次才给出中位数。缩放与近白对照参与计算敏感性分，其他对照用于诊断，均不改变源文件。
- 近邻未必是同一个字符。绘图软件、字号、抗锯齿、物体数量、截图和压缩都会影响读数。两项可用汇总各取一个有原图坐标的示例进入复核，所有原始测量保留。相互匹配和扰动对照不会分别计票。两项渲染汇总属于同一证据组。旧门槛 strict 下单独一组不能定案。默认[主动裁决](render-judge-v3.md)允许复测稳定且经过模型核查的重复图形单独给出初筛倾向，边缘只作辅助。没有利用这批图的标签拟合来源阈值。

## 每条证据保存在哪里

以批量输入 `images/sub/001.png` 为例，以下均相对输出目录。

| 文件 | 内容 |
| --- | --- |
| `summary.csv` | 每图状态、主裁决、解释、原图指标、候选数量、复核统计、文件位置和失败原因 |
| `reports/sub/001.png.json` | 完整图像测量、角色摘要、观察、每轮复核、最终裁决与引用 |
| `reports/sub/001.png.evidence.jsonl` | 每行一条，含图像 SHA-256。按 record_type 过滤 |
| `reports/sub/001.png.json.checkpoints/<配置摘要>/` | 当前图片与配置对应的中间结果、已验证模型回复和最终报告 |

断点中 `rendering.json` 与 `pixel_probes.json` 在第一次模型问答前保存。四个 `agent_*.json` 各在对应角色完成后保存。第四个角色的原始测量还保存在 `generation_trace.json`。每轮 `purification_round_*.json` 记录复核历史、图关系、事实分 fact_rewards 和来源分 rewards。decision.json 与 final.json 保存裁决和整图结果。

JSONL 中 `candidate` 行按 E 编号保存位置、原始观察、替代解释、工具引用、每轮盲读与复核、最终状态、裁决引用情况。保留、存疑、剔除和合并项全部可查。用 origin_fact 和 source_ids 关联 `tool_fact` 行。事实分按定位、可见复核一致性和直接工具支持三项取平均，明确反驳时清零。来源分按可靠性与判别力计，未保留或中性为 0。两者都不是概率。批量报告可用下面的代码筛出全部候选。

```python
import json
from pathlib import Path

for path in Path("results/render_four/reports").rglob("*.evidence.jsonl"):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["record_type"] != "candidate":
                continue
            review = item["review"]
            print(path.name, item["id"], item["agent"], item["finding"],
                  review["status"], review["fact_reward"], review["source_reward"])
```

`render_summary` 行含汇总及对照。原图的 `render_pair` 行用 R 编号记录两处框和距离，`edge_window` 行用 L 编号记录窗口及 24 个读数，`trace_patch` 行用 P 编号记录图块和排除原因。原图框为处理 EXIF 方向后的像素坐标，左上角为原点，右边和下边不包含在框内。工具复测记录按对应 size 和 frame 解释。

建议在未参与方案设计的论文上分别统计真实图、各生成器的正确率、弃判率、测量覆盖率和失败数。原有样本可检查复现性，不能据此断言跨生成器泛化或整体精度提升。
