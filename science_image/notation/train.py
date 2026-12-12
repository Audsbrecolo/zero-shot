"""Train a separate, non-merged Agent 3 adapter using only synthetic notation tasks."""

import argparse
from pathlib import Path

from ..encoding.train import train as fit_adapter
from ..model import MODEL
from .examples import pairs


def train(args):
    fit_adapter(args, pair_factory=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figures", dest="charts", type=int, default=360, help="每图生成规划与复核两个样本")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="允许无 GPU 时用小模型进行 CPU 测试")
    train(parser.parse_args())
