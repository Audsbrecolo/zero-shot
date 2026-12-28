# V7 证据裁决 Agent

从 `v7/main-agent` 分出。**新实验使用 `bash run_v7_evidence.sh`**，保留主调查员、专家工具、主动净化和复核。旧入口 `run_v7_main.sh` 仍可运行原来的自适应裁决。

[裁决提示词和规则](science_image/decision/evidence_judge.py) · [调查任务](docs/v7-main-agent.md) · [测试](test_evidence_judge.py)

完成的每张图只产生一个主裁决，`real` 或 `ai_generated`，局部 AI 编辑归入后者。模型不填最终标签。程序按以下顺序比较证据，`binary_comparison` 只复制主裁决，禁止回退旧的“实验二选一”。

1. 先检查事实、适用性和替代解释。去掉不稳定、冲突、重复和纯辅助记录。同源独立计分最多一次，组内相反票抵消整组。中性事实只能帮助定位。只保留已排除常规替代解释的方向性证据。
2. 每图在原图九宫格中取三个互不重叠的区域。优先有细节且含证据或 V7 候选框的位置。对比度只用于选区。Qwen 逐区记录观察、常规制图预测、生成或局部编辑预测和混淆因素。第二次调用仅看图、坐标和打乱的六条预测及混淆因素，逐项提供依据和局限。不提供两组归属、上次打分、文件名或真值。
3. **verified_groups**。独立组加权分有差距、领先方有一组强适用证据或至少两组独立支持，且无阻断冲突时，采用领先方。局部复核与其相反或没有支持时降为低置信，同源复查不再加分。
4. **crop_check**。上述门槛未满足则比较三个局部。0 表示无法核实，1 有反例，2 仅相容，3 有特异吻合。每对必须双方可核验且至少一方为 3 才计算生成预测减常规预测的差值，三个差值求和，正为生成、负为常规。标记低置信。
5. **relative_rank**。局部总差恰为零时，重新查看局部，按具体像素吻合程度对六条预测排序，每条要给局部九宫格位置和理由。程序按 6 到 1 分汇总，每方三项，总数 21 必有一方领先。此规则在证据难分时也会产生方向，可能放大顺序偏差或极微弱差异，单列为低置信。排序和格式校验无法保证模型观察正确。

两至三次局部复核调用复用同一 Qwen 权重，不能视作多个独立模型。分数未经校准。每个新裁决阶段格式错误会反馈重试一次。若仍无效，单图试跑报错，批量任务保留断点并继续，错误样本计入 pending，重新 go 可重试。检查 pending 为零再汇报全量指标。

## 复用旧服务器上的 yyc3090

在原有 `yyc3090` 文件夹内运行以下命令。新代码和结果放在旁边的新目录，保留原实验。按实际可用 GPU 替换 0。

```bash
OLD="$PWD"
cd ..
git clone --depth 1 --single-branch -b v7/evidence-judge https://github.com/Audsbrecolo/zero-shot.git zero-shot-v7-evidence
cd zero-shot-v7-evidence
ln -s "$OLD/.env3090" .env3090
export V7_INPUTS="$OLD/results/agents/inputs"
export RENDER_MODEL="$OLD/dual245/Qwen/Qwen3-VL-8B-Instruct"
bash run_v7_evidence.sh check
bash run_v7_evidence.sh smoke 0
```

试跑成功后执行。重新登录后需重设以上环境变量。

```bash
bash run_v7_evidence.sh go 0
bash run_v7_evidence.sh status
# 结束后
bash run_v7_evidence.sh pack
```

默认目录为 `results/v7_evidence/prepared/`，可设 `V7_ROUTE=grouped` 或 `fixed` 运行其他调度对照。用 `overview.json` 查各数据集的待处理数和按裁决方式、置信等级拆分的指标。用 `routing.csv` 查证据与反证 ID。逐图 JSON 的 `decision.evidence_judge` 和 JSONL 同名记录可复查组分数、R1–R3 原图坐标、六项预测与核验、必要时的排序。打包不含权重和原图。

---

# V7 主 Agent 与四专家协作实验

原分支 `v7/main-agent` 从 `v7/rtx3090-comparison` 新建。**启用主调查员用 `run_v7_main.sh`。** 原来的 `run_v75.sh` 保留为一致性分数对照。

[主 Agent 任务与示例](docs/v7-main-agent.md) · [实际提示词](science_image/main_agent.py) · [运行入口](v7_investigate.py)

主调查员首轮按图指派一至三位专家，给每位指定核查操作和区域。根据首轮未验证的观测决定补查一次或停止。原有四类工具候选、主动净化和独立裁决继续运行。默认用 V7 候选框，也可复用 V7.1 分组报告或运行固定四专家对照。

## 已有 yyc3090 环境

从 yyc3090 所在的父目录运行。新目录与旧实验隔离。根据实际路径调整 OLD。旧图像目录应包含 scifig125 和 aegis120，模型目录中应有 config.json 及完整权重。

```bash
OLD="$PWD/yyc3090"
git clone --depth 1 --single-branch -b v7/main-agent https://github.com/Audsbrecolo/zero-shot.git zero-shot-v7-main
cd zero-shot-v7-main
ln -s "$OLD/.env3090" .env3090
export V7_INPUTS="$OLD/results/agents/inputs"
export RENDER_MODEL="$OLD/dual245/Qwen/Qwen3-VL-8B-Instruct"
bash run_v7_main.sh check
bash run_v7_main.sh smoke 0
```

新机器可先用下面的安装步骤准备环境和图像，再设置本地 RENDER_MODEL。确认试跑成功且 0 号卡可用后执行 `bash run_v7_main.sh go 0`。查看进度用 `bash run_v7_main.sh status`，结束后用 `bash run_v7_main.sh pack`。

---

# V7.1–V7.5 科学图像自对照实验

这个分支基于 `experiment/rtx3090`，包含五个版本的代码与固定开发集对比。原有主裁决和二分类输出保持不变。仓库只含候选、模板和未分组 CPU 结果，不含 Qwen 权重或原始图片包。

| 版本 | 实现 |
| --- | --- |
| V7.1 同功能分组 | [Qwen 分组任务与格式校验](v7/consistency/semantic.py) |
| V7.2 图元自对照 | [候选提取](v7/consistency/objects.py) · [留一测量](v7/consistency/measure.py) |
| V7.3 多维字形 | [像素、SSIM、拓扑、轮廓、骨架、笔画和抗锯齿](v75/glyphs.py) |
| V7.4 反事实重渲染 | [参考组拟合与超额残差](v75/glyphs.py) · [字体模板构建](v75/bake.py) |
| V7.5 证据融合 | [依赖分组、去重与融合](v75/fusion.py) · [配对评估](v75/evaluate.py) |

[分组说明](v7/README.md) · [完整对照实验说明](v75/README.md) · [CPU 对比表](v75/example_cpu/metrics.csv) · [逐图分数](v75/example_cpu/scores.csv) · [配对差异](v75/example_cpu/paired.csv) · [离线交互页](v75/example_cpu/V7-comparison.html)

## 从 GitHub 独立运行

在 Ubuntu 上使用新的目录。以下步骤不影响现有 yyc3090。

```bash
git clone --depth 1 --single-branch -b v7/main-agent https://github.com/Audsbrecolo/zero-shot.git zero-shot-v7
cd zero-shot-v7
bash run3090.sh setup
bash run3090.sh data
bash run_v75.sh check
bash run_v7.sh test
bash run_v75.sh test
bash run_v75.sh cpu
```

已保留 yyc3090 的用户可在新仓库根目录设置以下路径，复用本机环境、图片和权重。已有完整图片时跳过 data，已有环境时跳过 setup。先确认 OLD 指向自己的旧目录，且新目录中尚无 .env3090。

```bash
OLD=/实际路径/yyc3090
ln -s "$OLD/.env3090" .env3090
export V7_INPUTS="$OLD/results/agents/inputs"
export RENDER_MODEL="$OLD/dual245/Qwen/Qwen3-VL-8B-Instruct"
bash run_v75.sh check
```

V7_INPUTS 应包含 scifig125、aegis120 两个目录。支持原包文件名和 GitHub 按 SHA256 命名的图片。RENDER_MODEL 指向含 config.json 和完整权重的本地目录。新增的 V7 脚本使用离线模式。没有本地模型时仍可跑 cpu。

## 真实分组和完整对比

先确认显卡空闲，下面用 0 号卡举例。smoke 成功后再 go。已有 V7 队列运行时等待它结束。

```bash
bash run_v75.sh smoke 0
bash run_v75.sh go 0
bash run_v75.sh status
```

已有本分支兼容的完整分组报告时，可将其放在 results/v7_consistency/reports 下，用 `bash run_v75.sh compare` 复用，不用重复调用模型。队列结束并完成汇总后运行 `bash run_v75.sh pack`。输出在 results/v75_compare 下。随仓库提供的 example_cpu 仅是原始候选池的开发集结果，不代表真实 Qwen 分组后的效果。

---

## 原 RTX 3090 分支说明

# 论文插图的零样本 AI 生成检测

给一张论文中的实验结果图、示意图或方法总览图，检查它更接近研究者常规绘制的图还是 AI 生成的插图。输入可以是折线图、柱状图、网络架构图，也可以是多面板结果对照。程序输出中文解释并保留逐条证据。论文里画了 AI 模型、展示 AI 输出或写有 “Generated Motion”，只说明论文展示了什么；需另行判断整张插图的制作来源。

这个分支有 21 张标为真实的 PNG。文件夹名、论文编号、原文件名和真假标签均不会进入模型提示。

| 样本目录 | 数量 | 例子 |
| --- | ---: | --- |
| [real/experiment figure](real/experiment%20figure/) | 10 | 双横轴折线图、柱状图、方法结果对照、遥感原图和掩膜 |
| [real/illustration](real/illustration/) | 5 | 编码器与解码器连接图、训练流程图、模块示意图 |
| [real/overview](real/overview/) | 6 | 框架总览、搜索空间、表格与网络结构组合图 |

这 21 张原图的 Git 文件哈希均与 SciFigDetect 的公开示例一致。每张对应一张 Nano Banana 生成图和两张 GPT 生成图，可以在相同论文主题下比较真假。[21 组原图与生成图对应表](examples/science/paper-pairs.csv)



## 5090 本地运行四个取证 Agent

新策略 `render_four` 依次核验科学逻辑、几何与拓扑、渲染一致性和底层生成痕迹。每个角色完成即保存。原图近邻、边缘窗口、图块和每条候选的复核历史可逐条查看。保留旧策略以便同图对照。

在已准备好 CUDA 版 PyTorch、torchvision 和英文 Tesseract 的环境下，先试一张仓库样例。批量命令中的 `images` 换成你的实际图片目录。

```bash
python -m pip install -r requirements-render-four.txt
python detect.py "real/experiment figure/2407.17115_fig1.png" --backend local --decision enhanced --policy render_four --show-evidence --out results/smoke/figure.json
python batch_detect.py "images" --backend local --decision enhanced --policy render_four --output-dir results/render_four
```

[主动补证自净化 V4 与新旧对照](docs/active-purification.md) · [主动裁决 Agent v3 与证据分级](docs/render-judge-v3.md) · [A800 双卡重跑 125 张、工具参与裁决和逐轮奖励](docs/a800-render125.md) · [运行准备、测量口径、证据字段和断点恢复](docs/render-four.md) · [渲染检测](science_image/rendering.py) · [四个角色](science_image/render_four.py) · [证据导出](science_image/evidence_log.py)

## 工具主动取证

`--policy tool_first` 在首次请求模型之前保存图表、节点、箭头、背景、OCR 和同字形测量。模型不能通过返回空观察删除工具候选。依旧使用冻结的多模态模型，保留旧策略供同图对照。

```bash
python -m pip install -r requirements-encoding.txt -r requirements-connections.txt -r requirements-notation.txt -r requirements-panels.txt
python detect.py figure.png --profile paper --mode agents --backend api --decision enhanced --policy tool_first --out results/figure.json
```

使用可用的视觉模型服务，并安装英文 Tesseract。命令自动启用对应工具。第一次断点 `pixel_probes.json` 中的 `leads` 是待核实的候选。每个专家、实际执行的自净化轮次和最终裁决沿用下表的断点格式。完整报告的 `image.probes` 保存测量结果，`candidates[].origin_fact` 指向复核记录。背景统计不会转成真假票。详见[适用范围和实验口径](docs/grounded-evidence.md)。

## 零样本复核策略

单图与批量命令使用 `--decision enhanced` 时默认按图选择专家。用 `--policy grounded` 固定四个专家并启用新核验，用 `--policy legacy` 复现旧策略。基础模式和单独的 `--purify` 保持原有行为。下文的原始自净化计分适用于 legacy。

[核验依据、复现命令、奖励计算和第 7 次实验回放](docs/grounded-evidence.md)

## 保存证据与断点续跑

单图和文件夹检测默认保存断点。中断后重新执行同一条命令，程序会跳过已完成的角色和自净化轮次。下列两条命令分别适用于单图和文件夹。

```bash
python detect.py "real/experiment figure/2308.14409_fig4.png" --decision enhanced --out results/000.json
python batch_detect.py real --decision enhanced --output-dir results/paper
```

第一条命令把最终报告写到 `results/000.json`，断点写到 `results/000.json.checkpoints/<指纹>/`。控制台会打印实际目录。不指定 `--out` 时使用 `results/checkpoints/<指纹>/`。批量报告保存在输出目录的 `reports/` 下，按图片相对路径分开保存。批量省略 `--output-dir` 时，同一输入目录与配置使用固定输出目录。

| 文件 | 可以查看的内容 |
|---|---|
| `agent_encoding.json`、`agent_connections.json`、`agent_notation.json`、`agent_panels.json` | 每个角色完成即写入检查摘要、带全局 ID 的候选观察、定位框和已启用的工具测量。没有候选时也保存空列表 |
| `generation_trace.json` | 启用痕迹测量时保存中性线索与测量结果 |
| `purification_round_0.json` | 首轮核验。`rewards` 按证据 ID 列出处理冲突、合并重复项后的分数，`decisions` 给出状态、分项与扣分，`history` 记录本轮盲读、判断理由和引用 |
| `purification_round_1.json`、`purification_round_2.json`、`purification_round_3.json` | 仅保存实际执行的轮次。1、2 为存疑项反馈，3 为增强裁决定向复查。`history` 中的 `resolution_reward` 表示该条是否脱离存疑状态 |
| `calls/` | 逐次保存通过格式校验的回复。未完成的角色或轮次会重建输入，复用相同输入对应的成功回复，失败的请求重新执行 |
| `decision.json`、`final.json` | 主裁决与可用的裁决奖励、完整报告备份。已完成的图片可直接恢复报告 |

用 `--checkpoint-dir` 指定持久化位置。程序按图片 SHA-256、模型配置、运行参数和检测代码区分断点，逐文件校验内容并原子替换。不要让两个进程同时写同一断点目录。恢复时保持输入、配置与断点路径一致。如果同名模型的权重已更换，或要做独立重复实验，使用 `--fresh` 保留旧断点并从头开始。更换输出文件名也可以单独保存一组实验。未开启自净化或没有语义候选时不会产生轮次文件。历史运行只保留日志时无法补回候选内容。

## 一张图是怎样判的

四个取证角色分别检查数据与视觉编码、流程与连接关系、文字与符号、面板与对应关系。它们各看全图和不同位置的放大图。四个角色共用一个模型。随后同一模型回看图片复核每条证据，裁决角色引用保留的证据给出结果。未启用额外工具或自净化且无需续页、分批和重试时，每图调用六次。

- `verdict` 是有证据约束的判断，可以是 `real`、`ai_generated` 或 `uncertain`。最后一项表示仅凭当前图像证据无法区分来源。
- `--binary` 适合做必须二选一的实验。若原裁决为证据不足，再加一次比较，将倾向写入 `binary_comparison`。保留原裁决以便统计弃判率。二选一结果不带经过校准的概率。
- `--mode direct` 是只给同一模型看一次全图的对照。可以用它与五角色方案在相同图片上比较。
- 用编辑器打开 JSON。`inspections` 写每个角色检查了什么，`candidates` 给出区域和替代解释，`reviews` 解释哪些观察得以保留。`image.boxes_xyxy` 可定位回原图。


## 多条观察与零样本证据自净化

在项目根目录运行。以下两条命令使用相同的本地基础模型，第二条启用自净化。若已有兼容服务，可给两条命令都加上 `--backend api` 和相同的 `--base-url`。

```bash
python detect.py "real/experiment figure/2308.14409_fig4.png" --show-evidence --out results/base.json
python detect.py "real/experiment figure/2308.14409_fig4.png" --purify --show-evidence --out results/purified.json
```

每个角色按实际发现返回零条、一条或多条观察。建议每页至多 6 条，模型用 `has_more=true` 申请续页。单页已返回的有效条目不会按 6 条截断。仅去掉前页中相同区域、位置、描述与定位框的记录。连续 12 页仍未结束或重试后仍然无进展时会报错，避免把未收集完的结果送入裁决。旧格式省略 `has_more` 时按末页处理。观察与裁决的输出预算为 2048 tokens，复核分批进行，每批至多 6 条、预算 4096 tokens。模型输出截断或格式异常可重试一次，部分有效的观察被抢救时会写入 `format_notes`。

默认显示各角色的条数与裁决引用的内容。加 `--show-evidence` 后会列出全部候选、复核状态和理由。JSON 中 `evidence_stats` 汇总各角色候选数、保留数、存疑数、剔除数、其中的合并数和引用数。观察条数不代表独立证据强度。

### 自净化如何影响裁决

`--purify` 仅用于 `paper` + `agents`，默认关闭以便控制推理开销。只在当前图像内反馈，无需训练、真假标签或参数更新。严格零样本对照时不传训练过的角色 LoRA。该开关不会自动打开工具，也不会改变原图。

1. **定位和盲读**。有精确位置时使用整图千分坐标 `box1000`，否则回退到原区域。按角色重看全图与带 ID 的原图裁剪，盲读提示中不提供原观察、位置描述、得分或来源倾向。各轮共用同一模型，盲读不能当作独立模型投票。
2. **核实和评分**。对照原观察、盲读、正常制图解释与已启用的角色工具。仅允许引用已展示、同角色、位置相容的测量 ID。有坐标时优先按框重合度分配，每个角色每个测量轮次每批最多展示 12 条。无适用工具时该项不计分。定位、工具支持、可见轮次的读数一致性、正常解释排查四项按适用项等权求均值。初始阈值为 0.75，重复合并扣 0.2，盲读和可靠测量共同否定扣 0.5。明确反证、成立的正常解释或已合并的重复观察会被剔除，未能核实的观察存疑。评分是启发式过程反馈，不是来源概率。
3. **关系和反馈**。跨批次检查同位置同描述的重复证据与共享测量，批内还可标记语义重复、支持、依赖或事实冲突。只复查存疑项，按问题扩大裁剪范围，对启用的角色工具按原规划以 90%、110% 尺度复测，超过像素预算时第二次改用 80%。`--feedback-rounds 0` 只做首次核验，`1` 或默认的 `2` 为最多追加的轮数。没有疑点时提前结束。
4. **原裁决流程**。仅把保留的观察及其关联交给裁决角色。事实冲突仍未解决时主裁决为 `uncertain`。生成痕迹和 AEROBLADE 单独复核、核对测量来源，始终为中性线索。使用 `--binary` 时，弃判后的二选一也不接收存疑、剔除或生成痕迹记录。

已安装各角色依赖时可同时启用工具。工具的原有选区范围不变，例如图表规划仍选择一个清晰图表。其余区域可报告可见观察，不能借用别处测量作证。

```bash
python detect.py "real/overview/2409.16586_fig5.png" --purify --feedback-rounds 1 --encoding-tools --connections-tools --notation-tools --panels-tools --trace-tools --show-evidence --out results/with_tools.json
```

按 ID 对照 `candidates`、`purification.history`、`reviews` 和 `verdict.evidence_ids` 可追踪一条观察的去留。`purification` 还保存定位、测量摘录、复查轮次、关系和未消解冲突。做消融实验时固定图片、模型、工具和后端，分别统计关闭自净化、仅初次核验、开启反馈的报告，同时比较准确率、弃判率和调用次数。`score_images.py` 会拒绝混合不同自净化设置的报告。

## 增强裁决 Agent

默认仍走原裁决。下面三条命令使用同一张图片和相同的基础模型。比较前两条时固定自净化设置、工具、后端和模型。第三条演示如何单独输出局部编辑。

```bash
python detect.py "real/experiment figure/2308.14409_fig4.png" --purify --decision baseline --out results/original.json
python detect.py "real/experiment figure/2308.14409_fig4.png" --decision enhanced --show-evidence --out results/enhanced.json
python detect.py "real/experiment figure/2308.14409_fig4.png" --decision enhanced --decision-scope aegis --out results/scope.json
```

增强模式仅用于 `paper` + `agents`，自动启用自净化。可叠加原有的角色工具、痕迹分支和 API 参数。工具主动取证和 render_four 会自动开启角色工具，其余策略可手动指定。AEROBLADE 单独启用。角色 LoRA 仅可用于旧策略。裁决调用共享基础模型，不加载专属适配器。严格免训练实验请勿指定训练过的 LoRA。推理不读取真假标签或历史样本，不更新参数。

### 如何阅读一张图的裁决

以下为通用增强模式及旧门槛的说明。四角色二类来源检测默认走[主动裁决](docs/render-judge-v3.md)，请看 `decision.adaptive`。加 `--render-judge strict` 可以对照原门槛。

1. 先看 `verdict` 和 `decision.outcome`。结果可以是采纳、证据不足、关键冲突未解决或裁决检查失败。若有初判，可在 `decision.initial` 对照其支持 ID、反证 ID 和替代解释。
2. 按 ID 查 `decision.assessments`。适用性审查结合原图、局部、盲读和引用的实际测量，区分观察是否可信与其对来源有无判别力。仅有视觉读数时标为 `visual_only`。不适用的记录不进裁决。中性观察、生成痕迹和 AEROBLADE 都没有来源票。
3. 查 `decision.fusion`。共享测量、重复或同一事实的不同解释按关系分组。组内同方向只取最大权重，组内方向相反则列入争议组，不计入独立支持总分。权重为自净化可靠性（限制到 0 至 1）乘以适用性（适用 1、受限 0.5、不可用 0）和判别力（强 1、弱 0.5、无 0）。主判断要求引用至少一组适用且有强判别力的依据，或两组独立的方向性依据。系数和门槛均为待验证的启发式规则，支持总分不代表生成概率。
4. 查 `decision.conflicts` 与 `blocking`。事实冲突先隔离双方，仅在另有独立依据且冲突不影响该依据时才继续。关键冲突最多发回一次，只重读争议区域并按原规划复测涉及角色已启用的工具。该轮在 `purification.history` 中使用保留编号 3，复核对照图扩大 42%（新策略盲读仍限制在原范围），复测使用原图尺寸的 75%。若仍有关键冲突，主裁决弃判。仅归因不同的观察进入假设比较。
5. 查 `decision.hypotheses`。各假设在独立上下文中检查支持、反证、未解释事实和待查项。只有本轮展示的 ID 可以被引用。各次调用共享模型，不能看成独立模型投票。
6. 查 `decision.counterfactual` 与 `stability`。对照实验只提供结构化文字记录，移除图片、先前判断、跨项复核描述及假设摘要，分别使用全部、仅引用组、去掉引用组、去掉纯中性组。对相同子集复用结果，无方向性依据时按规则弃判。仅当纯文字对照和主判断一致时评估子集变化。移除关键组后仍能得出原结论也可能有冗余依据。困难样本还按需单独调换证据和假设顺序、移除弱依据。
7. 查 `decision.reward`。分数是可用检查项中通过的比例。启用后，忽略最强反证、来源支持分低于竞争方向、仅靠引用组无法复现、纯文字对照给出相反来源、去掉中性组改变判断或顺序不稳定等情况会让主结果转为 `uncertain`。移除关键组的敏感性和移除弱依据的变化单独记录。该机制检查引用与预测的一致性，不能证明模型解释的每句话都正确。

### 分类范围与消融

- `--decision-scope binary` 为默认的来源二分类，另允许 `uncertain`。`--decision-scope aegis` 增加 `partial_ai`，此时 `ai_generated` 专指整图生成。局部来源需同时有区域定位及局部编辑依据。该模式只对接范围判断，不包含 AEGIS 全套基准任务。
- `--binary` 仍另存实验二选一结果。局部和整体 AI 合并为 AI，主裁决弃判时才强制二选一。原始 `verdict` 不变。
- `--decision enhanced` 启用下表所有模块。加相应 `--no-...` 可逐项关闭，例如 `--decision enhanced --no-counterfactual`。省略 `--decision` 并单独列出正向功能开关则只开启所选模块，仍共享自净化、适用性审核、证据分组与引用检查。用 `--decision-rounds 0` 可只分流不复测，默认最多 1 轮。自净化的 `--feedback-rounds` 另外计算。

| 功能 | 关闭后的处理 |
| --- | --- |
| `--evidence-fusion` | 各独立方向性证据组等权，保留去重与中性约束 |
| `--hypothesis-reasoning` | 跳过分假设调用 |
| `--conflict-resolution` | 不做分流与追加复测，未解事实冲突一律弃判 |
| `--counterfactual` | 跳过证据子集对照 |
| `--decision-reward` | 不按额外质量检查否决初判，仍执行引用和充分性约束 |
| `--stability-check` | 跳过顺序和弱证据扰动 |

完整模式的推理调用数随候选数和疑难程度增加。建议先小批运行，用报告的 `calls`、`seconds` 比较开销。可先用 `--evidence-fusion --hypothesis-reasoning --feedback-rounds 0` 做低调用量对照。

`python score_images.py manifest.csv` 使用 `image,label,report,source` 四列清单。真值只用于离线统计，路径相对于清单所在目录。按所选范围提供 `real`、`ai_generated` 和可选的 `partial_ai`。加 `--binary` 统计另存的二选一结果。不同裁决设置分开统计。除准确率与覆盖率外，报告包含分类型召回、平衡准确率、宏平均 F1、平均调用次数和主裁决证据对照结果。弃判计入全样本错误，缺少某一真值类别时平衡准确率和宏平均 F1 留空。反事实统计仅对有对应检查结果的样本给出分母和比例。

## 生成痕迹辅助分支

在原来的 `paper` + `agents` 命令上加 `--trace-tools` 即可启用。它在四个角色取证后、复核前运行，使用 CPU，不训练或加载新权重。测量本身不调用大模型，新增线索可能增加复核批次。默认关闭，便于在同一批图上做开关对照。

```bash
# 只测量原图像素。安装 requirements-image.txt 即可，无需模型或 GPU
python detect.py "real/experiment figure/2308.14409_fig4.png" --trace-only --out results/pixels.json

# 离线文字遮罩对照。另需 requirements-encoding.txt 以及 Tesseract 和 eng 语言包
python detect.py "real/experiment figure/2308.14409_fig4.png" --trace-only --trace-ocr --out results/masked.json

# 连接已经启动的图文服务，复用四个角色的定位结果。需安装相应工具依赖
python detect.py "real/experiment figure/2308.14409_fig4.png" --backend api --encoding-tools --connections-tools --notation-tools --panels-tools --trace-tools --out results/joint.json
```

六个工具位于 [science_image/generation_trace](science_image/generation_trace)。使用方向校正后的原尺寸图像，依照现有显示规则处理透明背景和高位深，再转为 8 位亮度。坐标框按原图左上角起算，右、下边界不计入。

| 文件 | 测量或筛选内容 |
| --- | --- |
| `semantic_mask_tool.py` | 复用已有文字框、图表元素、连接路径和面板边界。跳过触及遮罩的图块，保留面板内部。 |
| `patch_statistics_tool.py` | 按 32、64、128、256 像素边长各取至多 64 块，计算熵、方差、梯度、主灰度占比及直线跳变比例。 |
| `noise_residual_tool.py` | 从亮度中减去平滑成分，记录有符号残差的标准差及中位绝对偏差。 |
| `frequency_tool.py` | 加窗后计算二维频谱、径向功率、峰值比和高频能量占比。 |
| `autocorrelation_tool.py` | 对同一残差做零填充自相关，测量非中心峰及像素偏移。 |
| `trace_reliability_tool.py` | 排除低纹理与强直线，检查两个指标，平移图块复测，合并重叠或同频线索，最多保留三条。 |

**如何读报告**　查看 `image.generation_trace`。其中 `mask.sources` 记录实际用到的遮罩来源。未得到定位框时标为 `pixel_only`，不会自动启动其他角色的工具。`patches` 记录采样框、排除原因与复测结果，`limits` 为固定的经验筛选条件，未经概率校准。

- `review` 表示有稳定重复纹理待复核。图表网格、重复符号、自然纹理、缩放与压缩均可能产生类似现象。
- `no_stable_pattern` 表示有可测图块，但没有通过复测的线索。`insufficient_texture` 表示缺少可测图块。两者都不能证明图片真实。
- 联合检测时，`T1` 等线索与原有 `E1` 等观察均需复核。仅保留的线索进入裁决，方向固定为 `neutral`。只有痕迹线索时主裁决为 `uncertain`。弃判后的实验二选一不使用这些线索。
- `--trace-only` 不给出来源标签。统计准确率时使用联合检测的报告，并将开启与关闭此分支的实验分开统计。

### 可选的第七个工具 AEROBLADE

[aeroblade_tool.py](science_image/generation_trace/aeroblade_tool.py) 按 [CVPR 2024 论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Ricker_AEROBLADE_Training-Free_Detection_of_Latent_Diffusion_Images_Using_Autoencoder_Reconstruction_CVPR_2024_paper.pdf) 和[作者实现](https://github.com/jonasricker/aeroblade)计算整图自编码器重建误差。只用冻结的自编码器和 VGG 感知距离模型，无需训练、LoRA 或扩散去噪。已有命令保持原行为，单独使用 `--trace-tools` 不会加载这些权重。

先安装适合当前环境的 PyTorch 和 torchvision。首次启用时需要下载对应的自编码器和 VGG16 权重，后续可使用缓存。默认使用 CPU 和一个 SD1 自编码器以减少资源占用。可用 `--aeroblade-device cuda` 指定可用的 CUDA 设备。

```bash
python -m pip install -r requirements-aeroblade.txt

# 独立运行七项测量，无需启动 Qwen
python detect.py "real/experiment figure/2308.14409_fig4.png" --trace-only --aeroblade --out results/ae.json

# 同一张图分别用三个自编码器重建，重复提供 --aeroblade-ae 即可启用
python detect.py "real/experiment figure/2308.14409_fig4.png" --trace-only --aeroblade-ae sd1 --aeroblade-ae sd2 --aeroblade-ae kd21 --out results/ae-three.json

# 原有多角色流程加上七项测量。使用已开启的图文模型 API
python detect.py "real/experiment figure/2308.14409_fig4.png" --backend api --aeroblade --out results/ae-joint.json
```

联合模式中，`--aeroblade` 自动开启 `--trace-tools`，可与四个角色各自的工具开关合用。自编码器在运行脚本的机器上执行。预设为 SD1.1 的 VAE（`sd1`，FP16 权重以 FP32 计算）、SD2 Base 的 VAE（`sd2`，使用社区镜像）和 Kandinsky 2.1 的 MoVQ（`kd21`）。也可将 `--aeroblade-ae` 指向含有 `config.json` 和 Safetensors 权重的本地 Diffusers AutoencoderKL 或 VQModel 目录。

为控制大幅论文插图的显存和内存占用，整图 RGB 输入默认按比例缩至长边最多 512 像素，不放大小图。可用 `--aeroblade-max-side` 调整，测量短边至少需要 16 像素。对齐尺寸所需的右侧及底部填充在比较前去除。每幅图独立使用随机种子 1。六个基础工具仍在原尺寸运行，文字遮罩不应用于重建输入。

在报告的 `image.generation_trace.aeroblade` 下，`models` 记录各模型的 LPIPS-VGG 第二层误差，`min_error` 取最小值，`score` 为其相反数。分数越高表示越容易重建。`best_model` 只标明本次误差最小的自编码器。保持相同的自编码器组合和测量尺寸配置，才能在不同图片之间比较。

仅将整图结果作为一条中性线索 `T_AE` 送入复核。留白、规则线条、缩放和压缩都会影响误差。不能由此认定生成器、推断来源概率或单独判定真假。启用后，`texture_status` 保留原六项的测量状态，`status` 覆盖整个分支。独立测量报告中的 `calls` 只统计多模态大模型调用次数。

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

## Agent 3 文字与符号

在 `paper` 的 `agents` 模式下，`--notation-tools` 让基础模型先选最多四处单行文字和所需工具，再看原图局部及测量结果。不传 Agent 3 选项时，保留原有文字边缘测量和调用次数。

```bash
# 已启动兼容的图文服务时，可直接使用工具，不需要训练
python -m pip install -r requirements-notation.txt
python detect.py "real/illustration/2504.02160_fig2.png" --backend api --notation-tools --out notation.json

# 本地训练与推理需预装与 GPU 匹配的 PyTorch、torchvision 并备好 Qwen3-VL 基础权重
python -m pip install -r requirements-notation-lora.txt
python -m science_image.notation.train --figures 360 --out adapters/notation
python detect.py "real/illustration/2504.02160_fig2.png" --notation-lora adapters/notation --out notation-lora.json
```

`--notation-lora` 自动启用工具。本地传独立 PEFT 目录，API 模式传已挂载的独立别名。可与前两个角色的适配器同时使用。文字适配器仅参与 Agent 3 的规划和观察，证据复核和裁决使用基础模型。训练按种子合成 19 类样例，每图生成规划和观察两个目标，只更新语言层注意力的 LoRA 参数，不使用真假标签。仓库不含已训练的 8B 适配器权重。

默认 OCR 需要系统 Tesseract 和 eng 语言包。另装兼容的 PaddlePaddle、PaddleOCR 3.x 并准备权重后，可选 `--notation-ocr paddle`。`--pp-formula` 只在选用公式工具时额外调用 PP-FormulaNet-S。默认公式工具检查 OCR 文本中的括号、上下标和运算符结构，不执行公式。

`image.notation` 保存工具计划和测量，`TEXT1` 至 `TEXT4` 可通过 `image.boxes_xyxy` 定位。两个尺度的 OCR 原文见 `regions[].readings`，`disagree` 表示两次读数不同。字符分割与 OCR 无法对齐时跳过字形比较。字形相似度、基线偏移、近似拼写、单位换算均供复核。单位工具只解析支持的单位表达式，未识别时返回 `null`。请结合原图确认 μ 与 p、字体差异及标签所指对象，单个文字问题不足以判断制作来源。

## Agent 4 面板与对应关系

在 `paper` 的 `agents` 模式下使用 `--panels-tools`，可让冻结的基础模型规划面板检查并读取测量结果。无需训练或加载 LoRA。不指定 Agent 4 选项时，保留原有留白测量和调用次数。

```bash
# 免训练实验，需先启动兼容的图文服务
python -m pip install -r requirements-panels.txt
python detect.py "real/experiment figure/2308.14409_fig4.png" --backend api --panels-tools --out panels.json

# 可选的辅助任务微调实验。需备好 Qwen3-VL 基础权重和与 GPU 匹配的 PyTorch、torchvision
python -m pip install -r requirements-panels-lora.txt
python -m science_image.panels.train --figures 420 --out adapters/panels
python detect.py "real/experiment figure/2308.14409_fig4.png" --panels-lora adapters/panels --out panels-lora.json
```

`--panels-lora` 会开启面板工具。本地传独立 PEFT 目录，API 模式传服务端已挂载的独立别名。可同时启用前面三个角色的适配器。面板适配器只参与 Agent 4 的规划和观察，复核与裁决仍使用基础模型。训练入口合成 20 类样例，每图生成规划与观察两个目标，只更新语言层注意力的 LoRA 参数，不使用真假标签。仓库不含已训练的 8B 面板权重。免训练实验请省略所有 `--*-lora` 参数。

六个工具分别检查布局、编号与标题、输入输出对应、重复区域、空间配准和跨面板一致性。每次选取最多 12 个子图，复用现有 OCR、颜色距离和留白测量。默认使用系统 Tesseract 和 eng 语言包，可另装兼容的 PaddlePaddle 与 PaddleOCR 3.x 后指定 `--panels-ocr paddle`。OCR 不可用时保留几何测量并写入警告。

`image.panels` 保存计划、实际工具、原图像素框与结果。`source=hint` 代表模型建议框，`contour` 代表轮廓定位。`PANELS`、`GAP`、`FOCUS` 对应可复核的成对子图、候选留白位置和模型提出的放大选框。匹配矩阵按 `pair` 中的顺序从第一幅映射到第二幅。`unverified` 表示没有可靠几何配准，仍可查看掩膜边缘重合度或选框相似度。请结合原图排除共享对照、图例独立、非规则排版和预测误差。相似度及 `review` 中的候选疑点均不能单独判定制作来源。
