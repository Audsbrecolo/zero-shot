# 论文插图的零样本 AI 生成检测

给一张论文中的实验结果图、示意图或方法总览图，检查它更接近研究者常规绘制的图还是 AI 生成的插图。输入可以是折线图、柱状图、网络架构图，也可以是多面板结果对照。程序输出中文解释并保留逐条证据。论文里画了 AI 模型、展示 AI 输出或写有 “Generated Motion”，只说明论文展示了什么；需另行判断整张插图的制作来源。

这个分支有 21 张标为真实的 PNG。文件夹名、论文编号、原文件名和真假标签均不会进入模型提示。

| 样本目录 | 数量 | 例子 |
| --- | ---: | --- |
| [real/experiment figure](real/experiment%20figure/) | 10 | 双横轴折线图、柱状图、方法结果对照、遥感原图和掩膜 |
| [real/illustration](real/illustration/) | 5 | 编码器与解码器连接图、训练流程图、模块示意图 |
| [real/overview](real/overview/) | 6 | 框架总览、搜索空间、表格与网络结构组合图 |

这 21 张原图的 Git 文件哈希均与 SciFigDetect 的公开示例一致。每张对应一张 Nano Banana 生成图和两张 GPT 生成图，可以在相同论文主题下比较真假。[21 组原图与生成图对应表](examples/science/paper-pairs.csv)



## 一张图是怎样判的

四个取证角色分别检查数据与视觉编码、流程与连接关系、文字与符号、面板与对应关系。它们各看全图和不同位置的放大图。四个角色共用一个模型。随后同一模型回看图片复核每条证据，裁决角色引用保留的证据给出结果。通常每图调用六次，输出格式异常时允许重试。

- `verdict` 是有证据约束的判断，可以是 `real`、`ai_generated` 或 `uncertain`。最后一项表示仅凭当前图像证据无法区分来源。
- `--binary` 适合做必须二选一的实验。若原裁决为证据不足，再加一次比较，将倾向写入 `binary_comparison`。保留原裁决以便统计弃判率。二选一结果不带经过校准的概率。
- `--mode direct` 是只给同一模型看一次全图的对照。可以用它与五角色方案在相同图片上比较。
- 用编辑器打开 JSON。`inspections` 写每个角色检查了什么，`candidates` 给出区域和替代解释，`reviews` 解释哪些观察得以保留。`image.boxes_xyxy` 可定位回原图。


## 数据与视觉编码 Agent 的工具及 LoRA

加 `--encoding-tools` 让该角色先选图表、横纵轴类型、绘图区及工具，再结合测量结果复核。默认命令保持原流程。仅支持 `--profile paper --mode agents`，其他三个角色、复核与裁决使用基础模型。

```bash
python -m pip install -r requirements-encoding.txt
python detect.py "real/experiment figure/2308.14409_fig4.png" --backend api --encoding-tools --out results/chart.json
```

API 模式需先启动兼容的图文服务。默认 OCR 使用系统 Tesseract 及 eng 语言包。也可另装匹配的 PaddlePaddle 和 PaddleOCR 3.x，用 `--encoding-ocr paddle` 读取中文等文字。几何还原表随工具提供，另加 `--pp-chart2table` 可在选中表格还原工具时调用 PaddleOCR 的 PP-Chart2Table。可选模型首次使用需准备权重。OCR 不可用时记录警告，缺少刻度时不推算数值。

### 训练和使用专属适配器

在已安装兼容的 GPU 版 PyTorch（2.4 以上）和 torchvision、备好基础权重的环境运行。示例会训练并保存 PEFT 权重，仓库未附已训练的 8B 权重。

```bash
python -m pip install -r requirements-encoding-lora.txt
python -m science_image.encoding.train --model Qwen/Qwen3-VL-8B-Instruct --charts 360 --out adapters/encoding
python detect.py "real/experiment figure/2308.14409_fig4.png" --encoding-lora adapters/encoding --out results/chart-lora.json
```

`--encoding-lora` 自动启用工具。本地传训练产物目录，API 传服务端已经挂载的 LoRA 别名，`--model` 仍为基础模型。训练脚本用 Matplotlib 按已知绘图参数构造样本，每图生成规划与证据分析两个目标，只更新语言层注意力的 LoRA 参数。样本覆盖图类、坐标类型、位置、工具选择、数值偏差和替代解释，不使用真假标签。该模式包含辅助任务微调。

`image.encoding` 保存原图像素框、计划、工具名单、读数、警告和可复核偏差。图中有多个面板时只选一个清晰图表。颜色、轮廓和几何表均为估计，几何表依赖同一组测量。自动核对数值以带明确上方标签的普通竖柱和散点为主。双纵轴、断轴或校准失败时跳过相关数值核对。检查 `check_again` 的标签框和图形框，排除误读、舍入或人工标注错误后再解读，不能据此直接判定来源。

## Agent 2 流程与连接关系

在 `paper` 的 `agents` 模式下加 `--connections-tools`，即可用基础模型规划并调用连接工具。加 `--connections-lora` 会自动启用工具，仅在流程规划和流程取证时使用指定适配器。两个选项都不传时保持原流程。

```bash
# 已启动兼容的图文模型服务时，使用基础模型和连接工具
python -m pip install -r requirements-connections.txt
python detect.py "real/illustration/2504.02160_fig2.png" --backend api --connections-tools --out flow.json

# 本地训练和推理，需已安装与 GPU 配套的 PyTorch 和 torchvision，并备好 Qwen3-VL 基础权重
python -m pip install -r requirements-connections-lora.txt
python -m science_image.connections.train --diagrams 420 --out adapters/connections
python detect.py "real/illustration/2504.02160_fig2.png" --connections-lora adapters/connections --out flow-lora.json
```

本地使用独立 PEFT 目录，服务端使用已挂载的独立模型别名。可同时指定 `--encoding-lora` 和 `--connections-lora`。其他角色、复核、裁决和实验二选一使用基础模型。默认调用 Tesseract（eng），也可安装 PaddleOCR 后单独指定 `--connections-ocr paddle`。缺少 OCR 时记录警告并继续几何分析。

训练脚本按种子生成 14 类合成样例，每幅产生工具规划和观察复核两个训练目标。训练覆盖图类、节点框、箭头、路径、交叉与分支、选用工具、拓扑疑点及正常解释，不使用真假标签。此模式包含辅助任务微调。仓库未附已训练的 8B 适配器权重。

`image.connections` 保存选定面板、实际调用的工具及测量结果。节点框来源为 `contour` 或模型建议的 `hint`。节点、线段和交叉点使用面板像素坐标，乘以 `frame.scale` 再加 `frame.origin` 可还原原图位置。箭头索引从 0 开始。拓扑检查仅将有明确方向的连接计入有向边，另存方向不明的路径。未标记交叉保留歧义，反馈环、虚线和未找到路径都不能单独说明图片来源。拓扑检查发现待核对端点时，额外截取一处原图局部 `CONNECT` 供角色和复核流程引用。
