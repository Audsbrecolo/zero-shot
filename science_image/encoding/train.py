"""Train only the encoding adapter on generated plots. No authenticity labels."""
import argparse
import json
import random
from pathlib import Path

from ..model import MODEL
from ..paper import PAPER_CONTEXT
from ..prompts import BASE
from .examples import pairs


def attach(base, rank):
    from peft import LoraConfig, TaskType, get_peft_model
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=2*rank, lora_dropout=.05,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        bias="none",
    )
    return get_peft_model(base, cfg)


def batch(processor, images, prompt, answer):
    """Mask the actual expanded multimodal prefix, including all image patches."""
    import torch
    parts = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    messages = [{"role": "system", "content": BASE + PAPER_CONTEXT}, {"role": "user", "content": parts}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))})
    full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = processor(text=[full], images=images, return_tensors="pt")
    before = processor(text=[prefix], images=images, return_tensors="pt")["input_ids"]
    n = before.shape[1]
    labels = inputs["input_ids"].clone()
    if n >= labels.shape[1] or not torch.equal(before, labels[:, :n]):
        raise ValueError("聊天模板没有保留相同的图文前缀，停止训练。")
    labels[:, :n] = -100
    inputs["labels"] = labels
    return inputs


def train(args, *, pair_factory=pairs):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, set_seed
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"请选择新的适配器目录 {args.out}")
    if min(args.charts, args.epochs, args.rank, args.accumulate) < 1 or args.lr <= 0:
        raise ValueError("训练参数必须为正数")
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.cpu:
        raise RuntimeError("训练需要 GPU，小型模型的 CPU 测试请显式使用 --cpu。")
    dtype = torch.float32 if device == "cpu" else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    processor = AutoProcessor.from_pretrained(args.model)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa", device_map={"": device})
    net = attach(base, args.rank)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.train()
    net.print_trainable_parameters()
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    for epoch in range(args.epochs):
        order = list(range(args.charts))
        random.Random(args.seed+epoch).shuffle(order)
        total = len(order)*2
        for i, index in enumerate(order):
            for j, example in enumerate(pair_factory(index, args.seed)):
                step = 2*i+j
                group = min(args.accumulate, total-step//args.accumulate*args.accumulate)
                inputs = batch(processor, *example).to(device)
                with torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
                    loss = net(**inputs, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("训练损失异常")
                scaler.scale(loss/group).backward()
                if (step+1) % args.accumulate == 0 or step+1 == total:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    print(f"epoch {epoch+1}  {step+1}/{total}  loss {loss.item():.4f}", flush=True)
    net.save_pretrained(args.out, safe_serialization=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--charts", type=int, default=360, help="每图生成规划和证据两个样本")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="允许在无 GPU 时用 CPU 做小模型测试")
    train(parser.parse_args())
