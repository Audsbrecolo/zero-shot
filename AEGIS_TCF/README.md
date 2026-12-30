# AEGIS 文本约束生成图 · 三类科学图筛选集

从 [BUPT-Reasoning-Lab/AEGIS](https://huggingface.co/datasets/BUPT-Reasoning-Lab/AEGIS/tree/0e5e41e347db295766d2746b011db8f2a2c8f213) 的 3,121 张 text_constraint_fabrication 生成图中筛选，核对 1,795 条 real 记录。仅取该策略和对应的真实原图。PNG 保留原始编码及文件名，未缩放或重压缩。筛选和三类标签为本次整理新增，依据 AEGIS 类别、描述和缩略图判断，边界样本存在主观性。这些图片不属于 SciFigDetect 官方数据。

| 按生成图归类 | 生成记录 | 可配对 | 真实图去重 | 无对应原图 |
|---|---:|---:|---:|---:|
| Experimental Figure | 645 | 459 | 105 | 186 |
| Illustration | 465 | 212 | 60 | 253 |
| Overview | 138 | 96 | 18 | 42 |
| 合计 | 1,248 | 767 | 159 | 481 |

- 实验结果图包括统计图、热力图、谱图、数据分布、分析网络等 606 张可视化图，以及 39 张多组对比或有测量标注的结果图。可按 result_kind 细分。图形属于结果展示形式，无法据此认定有真实实验支持。
- Illustration 包括结构、机理、装置示意以及概念图。Overview 包括方法总览、流程图、系统框架和研究设计。
- 剔除纯样本照、无结果对照的原始医学影像或显微照片、单独公式、纯表格、封面、界面截图、标志和明显偏离科研图的内容。保留生成图对应的真实来源图，原图版式可能不同。
- 同一来源的不同生成图可能呈现不同图类。各包可独立使用，部分实图跨包共用，全局按 real_sha256 去重。生成图保留全部来源记录，按 fake_sha256 去重后有 1,219 份文件内容。duplicate_of_fake_id 标出与前一条记录内容相同的来源，空白代表首次出现。

## 直接查看 ZIP

完整解压每个包，再双击包内 index.html。可按生成模型、图类、来源编号筛选，点击图片查看原图。包内 manifest.csv 的路径相对该包，captions.json 按 source_id 记录官方 original_caption。01 和 02 是实验结果图配对集，03 和 04 是插图、总览配对集，05 与 06 只有未配对的生成图。

## 配对与实验

文本约束生成根据文本描述生成整张图。配对表示对应同一来源编号，不保证图像逐像素对齐。生成目录和模型名分别保留在 generator_folder、generator 字段中。fake_source、real_source 为官方仓库相对路径。fake_id、real_id 取自 metadata.jsonl 的 forgery_scope_discrimination 任务。

- exact 共 568 条，与 real 文件名完全相同。
- suffix_caption 共 187 条，Janus 或 Midjourney 文件名去掉末尾额外生成序号后命中 real，且另有同描述、无该序号的生成记录。
- suffix_id 共 12 条，同样按额外序号还原，真实图的类别及子类相符，缺少无序号同描述生成记录佐证，属于推断配对。对配对强度要求高时可单独排除。
- not_in_real 共 481 条，官方 real 目录没有对应编号，保留在未配对包中。未用相似图或局部编辑图补齐。

全量 3,121 条生成描述与规范化来源编号形成 867 组一一对应关系。入选 331 个来源编号。评测时用 source_id 分组，避免同一来源跨数据划分。按 SHA-256 去重后再计算总体指标，按生成器分析时保留来源。避免将路径、标签或模型名提供给检测器。

## 在 GitHub 目录中重建图片

仓库提供总清单 manifest.csv、分组统计 counts.csv 和下载校验脚本。使用 Python 3.9 及以上版本，无需第三方包。在本目录执行以下任意一条命令。重复运行会校验已有文件并补齐缺失文件，校验失败不会覆盖已有图片。

```bash
python3 fetch.py --paired --figure "Experimental Figure"
python3 fetch.py --paired
python3 fetch.py
python3 fetch.py --source /path/to/AEGIS --out AEGIS_TCF
python3 fetch.py --verify-only --out AEGIS_TCF
```

本地源目录下应包含 real 和 text_constraint_fabrication。缺少的文件从 Hugging Face 获取。总清单路径相对输出根目录。脚本重建图片，不创建 ZIP 中的浏览页。可加 --unique 仅下载筛选后每个生成文件哈希的首条记录。

## 来源与许可

数据来自 BUPT-Reasoning-Lab 发布的 [AEGIS](https://huggingface.co/datasets/BUPT-Reasoning-Lab/AEGIS)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。参见 [AEGIS 论文](https://aclanthology.org/2026.acl-long.976/)。本整理集对原始数据进行了筛选、配对和目录重组，保留原始图像内容。三类名称参照 [SciFigDetect](https://arxiv.org/abs/2604.08211)。
