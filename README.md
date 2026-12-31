# V10.0 · AEGIS TCF 科学图像复核（RTX 5090）

本分支在 V9.3 的代码基础上提供 V10 的独立入口。使用已有 V9.2 单图测量，先运行 CPU 工具，再由 Qwen3-VL-8B-Instruct 复核选中的图。原 V9 文档见 [README-v9.md](README-v9.md)。

## 新服务器快速启动

使用 Linux x86_64、Python 3.10–3.12（含 venv）、能够访问 GPU 的 NVIDIA 驱动和足够的可用磁盘。建议在数据盘预留 50 GB 以上，另留足够的 pip、临时文件空间。先执行 nvidia-smi 确认能看到目标 GPU。

将自己的 **TCF-V9-compare-736.zip** 或 **V10-TCF-3090.zip** 任选一个放到准备克隆的目录，不解压。仓库不含个人实验结果。脚本只在本机读取基线，两个包任选一个即可。

```bash
git clone --depth 1 --single-branch -b v10.0 https://github.com/Audsbrecolo/zero-shot.git zero-shot-v10
cd zero-shot-v10
bash run5090.sh start 0
```

start 依次导入、创建 .env5090 环境、安装依赖、检测 GPU、校验图片、准备权重、前台试跑最多两张待复核图片，成功后提交后台任务。显卡编号 0 可修改。看到“后台已提交”前请保持终端连接，或在 tmux 内运行。模型加载或下载失败时可重新运行，保存的单图结果会复用。首次批量运行可能需要较长时间，启动脚本不会关掉其他进程。试跑若全部格式失败，先检查日志及模型，试跑记录不会自动删除。

```bash
bash run5090.sh status
tail -n 20 v10-tcf/results_736/run.log
bash run5090.sh pack
```

正常结束自动打包。输出在 v10-tcf/results_736/ 中，文件名带已处理数和已复核数。运行时可随时打包。reviewed 为处理过的复核条数，含读不清与格式失败。中断后运行 bash run5090.sh go 0 续跑。

## 已有环境和缓存

- 压缩包在别处时先执行 `bash run5090.sh import /绝对路径/TCF-V9-compare-736.zip`。也接受旧的 V10 ZIP 或从旧版提取的 replay736.json。脚本只读取指定数据成员，不运行其中的代码。导入值保存在本地 v10-tcf/private/。不要将个人基线、日志、模型或缓存提交到公共仓库。
- 复用已有 Python 时设置 `export V10_PYTHON=/绝对路径/bin/python`，setup 会跳过安装。默认使用独立环境，安装 PyTorch 2.8.0 和 torchvision 0.23.0 的 cu128 版本。check 会导入依赖、检查计算架构并实际执行 BF16 CUDA 矩阵乘。不要把旧 .env3090 整体搬到 5090。
- 已有模型时设置 `export RENDER_MODEL=/完整路径/Qwen3-VL-8B-Instruct`。否则复用本地已有的同名目录或下载到仓库根目录。模型卡见 [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)。网络需能访问 PyPI、PyTorch 和 Hugging Face，HF_ENDPOINT 可指定自己的可信镜像。
- 设置 `export TCF_DATA=/原图片或六个AEGIS压缩包所在目录`，可复用原始数据或 V9 哈希缓存。直接使用旧缓存且不希望再复制时设置 `export V10_IMAGES=/绝对路径/v9-tcf/input_by_sha`。data 会校验内容，补齐缺件时仅接受哈希一致的图片。完全离线时按下节分步执行，先确保环境与模型已安装，并给 data 加 --offline。
- 未通过验证的图片不能进入推理。图片来源为 [AEGIS](https://huggingface.co/datasets/BUPT-Reasoning-Lab/AEGIS)（BUPT-Reasoning-Lab，按数据项目说明为 CC BY 4.0）。本分支使用[已有公开筛选清单](https://github.com/Audsbrecolo/zero-shot/tree/612ba66ce2bf37bceaece65d16c17db1474ccb14/AEGIS_TCF)。模型与原图不在仓库中。

## 分步命令

```bash
bash run5090.sh import
bash run5090.sh setup
bash run5090.sh check 0
bash run5090.sh data
bash run5090.sh model
bash run5090.sh cpu
bash run5090.sh smoke 0
bash run5090.sh go 0
bash run5090.sh status
bash run5090.sh pack
```

可用 worker 0 代替 go 0 前台运行。全部送审时，给 cpu、smoke、go、status、pack 统一追加 --deep，写入 results_736_deep，计算量更大。单机使用同一张卡时，请先等另一组结束。新服务器默认使用 736 张共同完成样本。若有原服务器 V9 完整目录，可设置 V9_HOME，给 data 和所有运行、查询、导出命令统一添加 --set live（已有的 V9.2 index）或 --set all（需要含 V9.0 基线的 measurements.zip）。切换了基线或模型配置请用 --out 指定单独的输出目录。

更多方法与指标说明见 [V10 说明](v10-tcf/README.md)。GPU 可用性和 Qwen 实际复核效果以目标服务器上的 check、smoke 与完整结果为准。
