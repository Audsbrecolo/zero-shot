# RTX 3090 单卡开发集

适用于有 Conda、NVIDIA GPU 和网络的 Linux 机器。进入自己的工作目录，确认 GPU 编号和空闲显存。建议预留 50 GB 磁盘空间。安装和下载期间需要访问 Conda、PyTorch、PyPI、GitHub 和 Hugging Face。

```bash
git clone --depth 1 --single-branch -b experiment/rtx3090 https://github.com/Audsbrecolo/zero-shot.git yyc3090
cd yyc3090
nvidia-smi
bash run3090.sh go
```

多张卡且未由调度器设置 CUDA_VISIBLE_DEVICES 时，在 go 后加分配给自己的 GPU 编号，例如 `bash run3090.sh go 1`。已设置 CUDA_VISIBLE_DEVICES 时省去卡号。使用项目内 .env3090 和 .cache，不需要 sudo。手头有完整 Qwen 权重时，可在首次启动前设置 `export RENDER_MODEL=/模型目录的绝对路径`。

首次 go 会安装环境、下载并校验图像、测试 CUDA 矩阵运算和 OCR，然后提交后台任务下载模型并依次跑两组图片。看到后台进程号后可关闭终端。模型真正加载成功需查看日志。重启机器后可重复 go，已校验的图片及有效断点可以复用。也可以用 setup 安装环境，data 只准备数据，check 检查环境和输入。

```bash
bash run3090.sh status
tail -n 30 results/agents/run.log
bash run3090.sh summary
bash run3090.sh pack
```

summary 和 pack 在任务退出后执行。正常应有 245 对，结果包在 results/agents/dual245_complete_*.zip。失败时可打 partial 包。压缩包内有 OCR 文本、逐图解释、错误信息和部分本地路径，请检查后分享。图片、模型、原始日志与断点留在本机。

## 数据与对照

- scifig125.csv 提供 [SciFigDetect](https://github.com/Joyce-yoyo/SciFigDetect) 的 123 张图与本仓库两张样本的固定来源。aegis120.csv 使用 [AEGIS](https://huggingface.co/datasets/BUPT-Reasoning-Lab/AEGIS) 的 40 组三元样本。实际下载按哈希校验，标签仅用于统计。
- 两份 -dino.csv 来自本仓库的 [GitHub Actions 第 51905688003 次运行](https://github.com/Audsbrecolo/zero-shot/actions/runs/51905688003) 的 V6A-DINOv2-L-245 产物。按哈希、ID、真值配对，仅用于汇总，不给四个 Agent 传递 DINO 分数。若要本地重测 DINO，先执行 `export RERUN_DINO=1`，所有命令都沿用这个设置，目录变为 results/rerun。
- 新 Skill 入口使用 batch_detect.py，render_four、active、adaptive、两轮反馈上限、额外二分类。主裁决允许弃权，二分类把整体与局部伪造均视作正类。overview.json 分数据集报告指标，paired.csv 按图汇合，agents.csv 统计各角色提交与复核数量。这批图片属于开发集。
