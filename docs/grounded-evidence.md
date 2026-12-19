# 论文图的零样本取证与对照实验

本次修改处理两种容易混淆的判断。第一，图上的现象是否真的存在。第二，该现象能否区分常规制图和生成式 AI。内容正确、图表清晰、OCR 正常都可以出现在两类图中。即使发现了科学错误，也需要考虑人为错误或处理方式。

## 如何选择策略

单图和批量入口均支持下表。省略 `--decision enhanced` 时，原有基础流程保持不变。直接调用 Python 的 `run` 时默认沿用 `legacy`，新策略需同时传入 `decision_options=DecisionOptions()` 和 `policy="adaptive"`。

| CLI 参数 | 角色 | 核验 |
| --- | --- | --- |
| `--decision enhanced --policy legacy` | 固定四个 | 原有复核和奖励，用作对照 |
| `--decision enhanced --policy grounded` | 固定四个 | 领域规则、局部盲读、位置检查、分项计分与提前停止 |
| `--decision enhanced` 或加 `--policy adaptive` | 按图选择 | 同 grounded，额外进行一次图类调度 |

新策略共用冻结的基础模型，拒绝显式角色 LoRA。推理不读取目录标签、配对原图、历史样本和人工标注。工具只测当前图片，奖励只用于当前图片的证据筛选。使用 API 时需自行保证服务端的模型别名对应所声明的基础权重。

使用同一模型、图片、工具和参数做三个独立对照。下面的命令假设已经按 README 配置模型、Tesseract 和四类工具的依赖。

```bash
for policy in legacy grounded adaptive
do
    python detect.py "real/experiment figure/2308.14409_fig4.png" \
        --decision enhanced --policy "$policy" \
        --encoding-tools --connections-tools --notation-tools --panels-tools --trace-tools \
        --out "results/$policy/000.json"
done

python batch_detect.py real --decision enhanced --policy adaptive \
    --encoding-tools --connections-tools --notation-tools --panels-tools --trace-tools \
    --output-dir results/adaptive-real
```

每个角色、每轮复核及其奖励都随断点保存。中断后原样重跑同一条命令。配置、代码或图像改变会创建新的断点，旧报告另存以免覆盖。若要复现历史版本，请使用当时的提交和依赖。

## 改动依据

1. 图类调度只看概览。图表、流程图、面板分别触发编码、连接、面板专家，文字角色始终执行。混合图取并集，图类不明时检查全部。调度结果见 `image.routing`，未运行的角色会标为 `skipped`。调度增加一次调用，复杂图上可能不省时。
2. 每个角色都规定可报告的现象与需排查的正常解释。一般描述进入 `checked`。当启用了相关测量，数值与几何标注超出误差、同字轮廓结构变化会生成独立的中性候选，保留原测量编号。字形优先检查相似度最低的三处轮廓变化。原始测量完整保存。
3. 局部盲读不展示全图、旧结论或扩大后的外部像素。相同裁剪合并显示，复核仍逐条记录。之后的对照环节可以查看原图和扩大区域。置信度至少 0.8 的 OCR 精确匹配词仅出现在框外时记录 `location`，不得获得来源奖励。重复文字有框内命中时不触发此规则。没有识别记录时不据此推断真假。OCR 可能遗漏重复文本，框外命中只代表存疑。
4. `purification.history` 分开记录 `raw_review` 和执行规则后的 `review`。只有明确说明生成痕迹或常规来源机制且排除替代解释，方向才可保留。位置重叠只能筛选可查证的记录。仅由模型断言、未引用工具 ID 的观察不能获得工具分。OCR 文字位置检查单独记录在 `assessment.location_check`。
5. 可靠性为定位、视觉复读、工具支持和替代解释四项之和除以 4。缺项不缩小分母，反证成立时可靠性归零。保留门槛为 0.75。判别力上限分别为 0、0.5、1。中性、冲突、存疑或剔除的观察不计来源奖励。只有精确定位、工具支持且已复核的同字轮廓异常可能取得强判别力，单个数值错误最多为弱。每轮 `reward` 为可靠性乘以判别力。裁决阶段可以调低判别力，融合时只乘一次，并合并共享工具记录的证据。所有分值均为待验证的启发式规则，不能当作概率。
6. 缺少归因依据的普通观察不再循环复核。复查后可见性、工具支持、替代解释、方向等状态没有变化时停止，冲突仍可交给仲裁。见 `purification.rounds[].stopped`。提前停止不把疑点转成已确认事实。

## 已完成的回放

使用[第 7 次运行](https://github.com/Audsbrecolo/zero-shot/actions/runs/50075405851)同一批次的分片 ZIP，每个分片只选一次。脚本检查断点链与校验和，仅重算初始复核后的规则，不重跑大模型。

```bash
python replay_purification.py artifacts/*.zip
python -m unittest discover -s tests
```

| 首轮完成的 18 张图，共 406 条记录 | 历史记录 | 新规则回放 |
| --- | ---: | ---: |
| 计划进入下一轮的条目 | 307 | 83 |
| 明确标出文字只在框外出现 | 0 | 2 |
| 保留的方向性证据 | 0 | 0 |

001 的 E19 把顶部图例写进右下角。061 的 E11 把底部横轴标题写进左上角。旧版已将两条置为存疑，新版进一步指出坐标冲突。旧版记录没有新版的 basis 字段，回放不能验证新提示、路由、真实调用耗时或分类准确率。

## 评价证据与最终结果

按 README 的清单格式，用 `python score_images.py manifest.csv` 分版本统计严格准确率、平衡准确率、覆盖率、已判样本准确率和调用次数。主结果保留弃判，另行报告失败和超时。对照组应使用相同图片，按论文分组，未参与规则设计的论文和生成器单独留作测试。配对信息只用于事后比较。

有人工核验时可加 `--annotations annotations.csv`。每行三列 `report_sha256,id,annotation`，依次填原始 JSON 文件的 SHA-256、报告中的证据 ID 和人工标签。标签可选 `false`（事实不成立）、`context`（事实成立但无法区分来源）、`useful`（事实成立且有来源判别价值）。缺少标注时不推算证据准确率。统计基于已标注子集，报告覆盖数量、净化前后错误占比、有效证据保留率，并将错误证据的剔除和存疑分开统计。
