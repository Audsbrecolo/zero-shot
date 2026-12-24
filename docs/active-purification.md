# 主动补证自净化 V5-C

`render_four` 在增强裁决下默认使用 `--purification-mode active`。保留四个取证角色、原图和零样本推理。规则在单图内选工具，模型不能指定外部命令。模型权重不更新，不输入文件名、标签、其他图片或标注示例。奖励只记录过程质量。

## V5-C 事实分级

默认的 `active` 模式将观察事实和来源判断分开处理。`standard` 保留原来的提示词、固定分母和 0.75 门槛，供对照使用。报告中的 `purification.settings.scoring` 为 `graded_v5c`，各档下限记录在 `fact_thresholds`。旧字段 `threshold` 仍为 0.75，表示强档下限。

| 可靠性 | `fact_tier` | 通过事实核验后的用途 |
| --- | --- | --- |
| ≥ 0.75 | strong | 保留事实，单独判断来源依据 |
| ≥ 0.50 且 < 0.75 | weak | 保留事实，来源判别力至多为弱 |
| ≥ 0.30 且 < 0.50 | context | 仅作上下文，来源权重为零 |
| < 0.30 或核验未通过 | unsure | 存疑，按预算补证 |
| 明确反证、复核明确剔除、程序标记或重复合并 | drop | 剔除，记录理由 |

- `reliability` 对定位、工具支持、视觉一致性与正常解释检查的可用项取平均。无适用工具和不涉及归因的检查记为 null，实测零分仍计入。正常解释成立时该项为 0，未排除为 0.5，已排除为 1。`fact_reward` 只取前三项可用值的平均，明确反证和数值冲突等仍会归零。
- 没有适用工具时，要求连续两轮盲读可见且与原观察吻合，当前复核建议保留。第一轮记录 `repeat_read`。如设 `--feedback-rounds 0`，单次纯视觉确认仍存疑。读数不可见、工具矛盾、定位冲突、数值冲突、补测不稳定和证据图冲突仍可阻断保留。
- `reviews[].status` 沿用 keep、unsure、drop。保留的观察可以是中性的，正常解释成立或未排除时不授予语义来源票。context 档和正常解释已成立的记录也从工具筛选分中排除。其余独立复测的整图统计按原有规则审核。事实等级不能替代来源裁决。
- 各轮查看 `purification.rounds[].fact_tiers`，最终查看 `reviews[].fact_tier` 和 `decision.adaptive.items` 的 `fact_tier`、`eligible`、`why`、`weight`。统计时分别报告事实保留率、主裁决覆盖率和已判准确率。

## 一张图如何复核

1. 四个角色完成即分别保存。第 0 轮先独立盲读，再核对原图、初始读数和正常制图解释。每条证据保留自己的 ID、框、疑点及原始回复。
2. 针对存疑项和初审保留的非零工具方向，控制器按证据类型选择复测，按疑点生成检查问题。以原图像素重新计算，直接把工具结果绑定到原证据。标准对照沿用原角色的整套工具重跑逻辑。
3. 补测结果先写入独立断点。盲读只看原始局部和复查任务，隐藏上轮回答和补测读数。复核时再显示补测事实，隐藏带符号的来源得分。工具记录由程序关联，不能由模型编造。OCR 仅接受置信度至少 0.8 的框内读数，命中原词可修正先前“只在框外找到”的记录。
4. 新证据与原观察同组。重复图形或直边的非零分变为零记为 `neutral`，正负号反转记为 `unstable`。同区域柱数不一致、空白区出现明显连通笔画也记为 `unstable`。两类结果都保留原有的 `supplement_unstable=true` 排除标记。该项的来源奖励归零，撤销投票资格并从强制二分类工具均值中排除，保留原读数和异议。侧面核验未提供有效数据时不据此否决。对稳定的渲染方向，主裁决采用保守的幅值上限。补测不会为原证据增加新的一票。
5. 仍有疑点时可换第二种参数再测。通常在已解决、工具不可用、出现不稳定或达到上限时停止。未解决的事实冲突另走原有定向复查，历史补证仍然生效。最多两轮普通反馈，可用 `--feedback-rounds 0` 只做初审并保留原有冲突机制。
6. [裁决 Agent](render-judge-v3.md)接收合格证据、补测摘要与反证，再做可比性、竞争解释、证据组移除和倒序检查。自净化的阈值复测与裁决端的 85% 缩放及空间检查是不同检查，均不增加独立票数。主裁决允许弃判，另开 `--binary` 才有单列二选一。

## 分阶段复现实验

- V5-B1 在主动模式下按实际拼图格号指定任务。共享的框只占一格。同一 ID 的完整记录完全相同时只计一次，历史中记录 `reading.duplicates_removed`。内容矛盾、ID 缺失或字段非法仍重试，必要时拆批。恢复读数不代表确认了两个对象可比。
- V5-B2 遇到读数或定位问题会在原框内放大小图。没有定向分数且存在文字位置疑点时，优先核对 OCR（底层痕迹除外）。首次补测归零且仍存疑时可换参数再测，任何一次归零都会保留排除标记。没有关键冲突时，方向反转会停止继续补测。无定向分数且已定位文字、仅剩可靠性问题，或有效补测后盲读与核验状态均未变化时，可提前停止。工具暂不可用和事实冲突沿用原有处理。
- V5-B3 在盲读阶段为多格任务记录 `comparability`。最终 `reviews` 与 `decision.adaptive.items` 分列 `visual_status`、`measurement_status`、`supplement_change`，最后一项区分 neutral、reversed、changed。保留原有事实分和来源分，新增的两项仅作诊断，不改变投票权或裁决门槛。

| 诊断字段 | 口径 |
| --- | --- |
| `stability_reward` | confirmed 次数除以 confirmed、neutral、unstable 次数之和。无可用复测时为 null。OCR 命中和缺测不计入分母。 |
| `comparability_reward` | 最近一次盲读明确可比为 1、不可比为 0。单格、读数缺失、不可见或未确认均为 null。仅描述局部样例，不代表整图来源。 |

## 主动工具

| 待核实的对象 | 第一次与第二次复查 | 解释边界 |
| --- | --- | --- |
| 重复图形 | 前景阈值从 160 改为 144、176，重新提取连通域、近邻 Q10 及配套对照 | 分割稳定不能证明同一字符 |
| 边缘 | 跨边灰度差阈值从 30 改为 24、36，重算原图和各对照的窗口统计 | 只作辅助，局部看不清不会直接删除全图统计 |
| 柱数与图例 | 用颜色通道极差阈值 14、18 再分割，要求相同图表区域 | 需排查堆叠与漏画系列 |
| 箭头与孤立节点 | 用 195、215 重测尖端前方，205、220 重测椭圆外环。最大连通块至少 4 像素时质疑“空白” | 不能凭笔画存在推断实际连接 |
| 文字与其他未结构化观察 | 框内放大识别，再用 Otsu 二值化识别。保留最多 16 个高置信度词和原图位置 | 英文 Tesseract 未读出文字不能证明不存在 |
| 底层生成痕迹 | 向水平、垂直方向平移局部图块，排除部分低纹理和直线干扰，再测高频残差及频谱 | 仅作上下文，不独立归因 |

## 审计输出

- `purification_tools_1.json` 和 `purification_tools_2.json` 在实际补证后、调用本轮模型前写入。图片、代码和配置一致时续跑可复用。
- 逐图报告 `purification.history[证据ID]` 内的 `supplement` 包含任务、测量框、参数、读数和状态。每轮保留 `fact_rewards`、`source_rewards`、`anomaly_rewards`、`instrument_scores`，新增事实分变化 `fact_deltas` 和从存疑变为保留或剔除的标记 `resolved_from_unsure`。状态改变不代表判断正确。
- `.evidence.jsonl` 中按 `record_type=purification_tool` 查看。批量汇总表中 `supplement_calls` 是按证据的补测次数。confirmed 表示复现测量，located 表示框内命中原词，measured 表示取得其他读数，unstable 表示测量敏感，missing 合计未取得结论与工具不可用。次数不能解释为独立证据条数。
- 批处理 CSV 的 `blind_deduplicated` 按轮次和 ID 计合并过的读数，`blind_missing` 计最终未取得的盲读。补测归零独立计入 `supplement_neutral`，`supplement_reversed` 是 `supplement_unstable` 次数中属于渲染方向反转的子集。
- 检查 `decision.adaptive.items` 的 `why`、`supplements` 和 `weight`，再对照 `verdict`、`binary_comparison`。历史实验的 `source_reward` 与本轮事实确认分分开解读。

## A800 同图对照

使用已有的 run125.zip 和同一模型。分别运行两次，等前一组结束再启动下一组。启动脚本的默认目录仍使用旧版本名。请在启动、检查和查看状态时显式指定同一组新目录，避免覆盖旧结果。

```bash
cd ~/zero-shot-new
git pull --ff-only origin scitifical_image
export RENDER_OUT="$PWD/results/render125_v5c"
export RENDER_PURIFICATION=active
bash run_a800.sh check && bash run_a800.sh start
bash run_a800.sh status
```

主动实验完成后，再运行标准反馈对照。

```bash
export RENDER_OUT="$PWD/results/render125_v5c_standard"
RENDER_PURIFICATION=standard bash run_a800.sh start
RENDER_PURIFICATION=standard bash run_a800.sh status
```

两组都完成后运行以下命令。程序按图片名配对，核对图片摘要、标签和裁决模式。应固定代码、后端、模型与其余运行设置。缺失及失败单列，分开统计主裁决和二选一。可选 CSV 需要使用新文件名。

```bash
python compare_purification.py results/render125_v5c_standard results/render125_v5c --csv results/feedback_delta_v5c.csv
```

单独与初始工具比较可用 `python replay_render_tools.py results/render125_v5c --compare`。比较时同时报告覆盖率、已判准确率、两类召回和失败数。旧清单离线回放仅检查测量机制，不能替代完整模型实验。用于发现问题的开发集不能证明未知生成器泛化。
