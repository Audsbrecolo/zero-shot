# 从一张论文图开始读代码

可以先打开 [2308.14409_fig4.png](../real/experiment%20figure/2308.14409_fig4.png)。这张图画了两条 PSNR 曲线，底部横轴表示适配间隔，顶部横轴表示 LoRA 参数。两个轴分别对应不同变量，刻度方向不同也可以成立。取证角色要先找准“哪条线读哪个轴”，才有条件讨论数据与标注是否矛盾。

另一个例子是 [2411.15231_fig5.png](../real/illustration/2411.15231_fig5.png)。图中有 Encoder、Decoder、节点和带方向的连线。可以沿一条线追踪两个端点。图上的交叉和省略号都需要结合全图解释。[2409.16586_fig5.png](../real/overview/2409.16586_fig5.png) 把框架与搜索空间并列，图例中的箭头样式是核对两者对应关系的依据。

| 按执行顺序读 | 这一段解决的问题 |
| --- | --- |
| [detect.py](../detect.py) 中的 `main` | 读取单张图片路径和命令行参数，默认选用 `paper`，装载一次模型，调用下方流程，输出中文结果。 |
| [science_image/views.py](../science_image/views.py) 中的 `ImageViews` | 校正方向、处理透明背景、记录文件指纹。保存全图预览和局部视区的像素坐标。论文模式跳过纹理块匹配。 |
| [science_image/paper.py](../science_image/paper.py) 中的 `paper_tiles` | 生成四个略有重叠的局部视区 Z1–Z4。普通图按象限分；横长图沿横向分四块；竖长图沿纵向分。这样超宽公式图不会只剩一条压扁的小字。裁剪是固定视区，可能仍跨越面板边界。 |
| 同一文件的 `PAPER_ROLES` 和 `PAPER_CONTEXT` | 写明每个角色的任务、所看的局部和“来源”的含义。内容不引用测试图的文件名、论文编号或真假标签。修改角色分工主要看这里。 |
| [science_image/model.py](../science_image/model.py) 中的 `LocalModel`、`HttpModel` | 前者在 GPU 加载权重，后者连接已启动的视觉服务。两者都接收文字和像素，返回模型文本。 |
| [science_image/prompts.py](../science_image/prompts.py) | 定义候选、复核、裁决所用的公共提示和输出格式。旧显微图角色也在这里。 |
| [science_image/pipeline.py](../science_image/pipeline.py) 中的 `run` | 依次调用四个取证角色，为观察编号，再让模型对照全图和证据局部复核。裁决只可以引用保留的编号。`field`、`rows`、`observation`、`review`、`decision` 检查每一步返回的内容。同一角色可返回多条观察，各自编号并复核。重试后若仍有无效条目，保留有效条目，并在 `format_notes` 标明跳过的位置和原因。 |
| 同文件的 `report` | 汇总判断和实际调用次数。启用 `--binary` 后，若主裁决弃判，额外记录一个强制比较结果；已有明确主裁决时直接复用。 |
| [core/common.py](../core/common.py) 和 [core/metrics.py](../core/metrics.py) | 前者读取模型返回的 JSON，遇到同名字段重复就报错。后者分别统计全部图片与已给出明确判断的图片。 |
| [score_images.py](../score_images.py) | 读带来源标签的 CSV，逐张核对文件指纹后计算指标。`--binary` 统计二选一结果。默认把弃判计入总样本，另报明确判断覆盖率。 |
| [tests/test_paper_figures.py](../tests/test_paper_figures.py) 和 [tests/test_science_image.py](../tests/test_science_image.py) | 检查长条图覆盖、标签隔离、二选一与原裁决分别保存、复核编号、错误处理和计分。 |

## 验证范围

该分支的 `real/` 中 21 张 PNG 均已实际解码，并通过论文模式的预览和局部裁剪检查。其中一张柱状图为 10800 × 3600 像素，一张量子电路图为 1559 × 134 像素。目录标签来自仓库，未逐篇核实制图历史。该集合可统计真实类误报和弃判，评估 AI 类召回率需要来源已知的生成插图。

验证单图和离线代码测试可在仓库根目录运行。

```bash
python -m unittest discover -s tests
python detect.py "real/experiment figure/2308.14409_fig4.png" --backend api --binary --out results/line-chart.json
```

## 使用同题生成图

[paper-pairs.csv](../examples/science/paper-pairs.csv) 的每一行对应分支中的一张原图。`git_blob` 为原图的 Git 对象哈希，`real_url` 是上游真实样本。`banana`、`gpt_v1`、`gpt_v2` 是同论文、同图号的三个合成对照链接。21 行均通过了本地原图与上游原图哈希匹配，共有 63 个合成样本路径，分属两个生成器。链接固定到上游提交 24093d01。项目方将两类生成器标为 Nano Banana Pro 和 GPT-image-1.5。[SciFigDetect 官方数据说明](https://joyce-yoyo.github.io/SciFigDetect/)

CSV 只用于人工选择样本与事后计分。复现时给程序输入一张图片，独立得到预测，再读取真实标签核对。比较不同生成器时分别报告结果，按论文或原图分组，避免把同一原图的多个变体当作互相独立的证据。

## 端到端单图实测

每行都实际调用了同一 Qwen3-VL-8B-Instruct（Q4_K_M、F16 视觉投影）。使用 llama.cpp b8219 的本机 HTTP 接口、6144 上下文、每个视图最多 480 个视觉 token。选择三种类别各一张原图，并选折线图的 GPT 第一变体作同题 AI 对照。模型只读取像素和任务提示，未读取文件名、目录、外部配对表或标签。各样本分别运行，报告保留实际调用次数，包括格式重试与强制二选一。

| 单图实测报告 | 数据来源标签 | 有证据约束的主裁决 | 实验二选一 | 调用数 |
| --- | --- | --- | --- | ---: |
| [仓库双横轴折线图](../examples/science/paper-reports/experimental.json) | real | 证据不足 | 倾向常规制图 | 9 |
| [仓库编码器/解码器示意图](../examples/science/paper-reports/illustration.json) | real | 证据不足 | 倾向常规制图 | 11 |
| [仓库框架总览图](../examples/science/paper-reports/overview.json) | real | 证据不足 | 倾向常规制图 | 9 |
| [同题 GPT-image-1.5 折线图](../examples/science/paper-reports/gpt.json) | ai_generated | 证据不足 | 倾向常规制图 | 9 |

四张的主裁决均为“证据不足”，明确判断覆盖率为 0/4。强制二选一时四张都选了常规制图，三张真实原图判对，唯一的生成图漏检。对这四张全部猜真实也会得到相同结果。原始折线图的四个取证角色反复引用同一项图例与符号对应关系；同题生成图也具备这项特征。复核把这些观察全部保留并标为中性，不能把它们当成四条独立的来源证据。

上述真实类均取自当前分支，生成类取自 CSV 第一行的 gpt_v1 列。样本经过挑选，用来检查不同图类和真假对照是否能跑通。如此小的样本无法支持准确率或统计显著提升结论。生成图与同题原图的尺寸均为 574 × 349 像素。

复现同题生成图：

```bash
mkdir -p results
curl -fL 'https://raw.githubusercontent.com/Joyce-yoyo/SciFigDetect/24093d014b0e09f40c7904f28de3022c07ba17e6/SciFigDetectDataset/gpt/variant_1/experimental%20figure/2308.14409_fig4.png' -o results/chart-control.png
python detect.py results/chart-control.png --backend api --binary --out results/chart-control.json
```

## 用自己的图片计分

在仓库根目录创建 UTF-8 编码的 `labels.csv`。每行填入图片、已知来源标签、这张图的检测报告和来源名称。相对路径从 CSV 所在目录算起。下面这一行引用了分支中已有的样本和报告，可以直接运行。

```csv
image,label,report,source
real/experiment figure/2308.14409_fig4.png,real,examples/science/paper-reports/experimental.json,SciFigDetect原图
```

```bash
python score_images.py labels.csv
python score_images.py labels.csv --binary
```

第一条命令统计主裁决，第二条统计报告中的二选一结果。加入已知的生成图时，标签填 `ai_generated`，来源填生成器名称。计分程序会核对图片与报告的 SHA-256 指纹。同一清单中的模型、后端、运行模式和图像类型须一致。比较五角色与单次看图时，使用相同图片，为各模式分别建立清单。同一原图及其变体应放在同一数据划分中。

| 字段 | 怎样读 |
| --- | --- |
| `n`、`uncertain`、`coverage` | 样本总数、证据不足的张数，以及给出明确判断的张数占总数的比例。 |
| `accuracy_all`、`accuracy_decided` | 前者用正确张数除以全部张数，后者只在明确判断的样本上计算。全部弃判时后者为 `null`。 |
| `ai_recall_all`、`real_recall_all` | 在已知为 AI 或真实的图片中，各有多少比例判对。缺少该类样本时为 `null`。 |
| `by_source` | 每个数据来源各自的结果，可用来检查某个生成器是否特别容易漏检。 |
