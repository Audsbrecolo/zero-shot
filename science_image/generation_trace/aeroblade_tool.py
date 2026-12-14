"""Optional AEROBLADE inference for paper figures (Ricker et al., CVPR 2024).

See https://github.com/jonasricker/aeroblade. Only the frozen autoencoder
and the second VGG LPIPS layer are needed. No denoising pipeline or fitting.
"""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

# Each entry identifies a Diffusers autoencoder subfolder, never an entire pipeline.
# SD2 uses a community mirror. SD1's safetensors release stores fp16 parameters.
PRESETS = {
    "sd1": ("CompVis/stable-diffusion-v1-1", "574555a657f0c8d6e970a02c7e095e9d4220dcbf", "vae", "fp16"),
    "sd2": ("sd2-community/stable-diffusion-2-base", "f5bc1bd97485577aa0b946fa8a9004e2ec147402", "vae", None),
    "kd21": ("kandinsky-community/kandinsky-2-1", "04b366659663bf60deacb96fd3e38f1cb39a3be4", "movq", None),
}
SEED = 1


def _load_ae(name, kl, vq):
    if name in PRESETS:
        repo, revision, folder, variant = PRESETS[name]
        source = dict(revision=revision, subfolder=folder, variant=variant)
        cls = vq if folder == "movq" else kl
        meta = dict(name=name, repo=repo, **source)
    else:
        repo = Path(name).expanduser()
        if not (repo / "config.json").is_file():
            raise ValueError("请指定 sd1、sd2、kd21 或带 config.json 的本地自编码器目录。")
        kind = json.loads((repo / "config.json").read_text(encoding="utf-8")).get("_class_name")
        if kind not in ("AutoencoderKL", "VQModel"):
            raise ValueError("本地模型须为 Diffusers AutoencoderKL 或 VQModel。")
        cls = vq if kind == "VQModel" else kl
        variant = None if (repo / "diffusion_pytorch_model.safetensors").exists() else "fp16"
        source = dict(local_files_only=True, variant=variant)
        meta = dict(name=repo.name, local=True, variant=variant)
    ae = cls.from_pretrained(repo, use_safetensors=True, **source)
    meta["type"] = cls.__name__
    return meta, ae


def _prepare(image, max_side):
    # Scale both sides together only when needed. Never interpolate to a square.
    rgb = image.convert("RGB")
    if max(rgb.size) > max_side:
        ratio = max_side / max(rgb.size)
        rgb = rgb.resize(tuple(max(1, round(v * ratio)) for v in rgb.size), Image.Resampling.LANCZOS)
    if min(rgb.size) < 16:
        raise ValueError("AEROBLADE 测量短边至少需 16 像素，请使用更大原图或调高 --aeroblade-max-side。")
    return rgb


def _reconstruct(ae, x, torch):
    height, width = x.shape[-2:]
    stride = 2 ** (len(ae.config.block_out_channels) - 1)
    padded = torch.nn.functional.pad(x, (0, -width % stride, 0, -height % stride), mode="replicate")
    encoded = ae.encode(padded * 2 - 1)
    if hasattr(encoded, "latent_dist"):
        # Isolated CPU generator matches the reference single-image sampling protocol.
        z = encoded.latent_dist.sample(generator=torch.Generator().manual_seed(SEED))
        decoded = ae.decode(z).sample
    else:
        decoded = ae.decode(encoded.latents, force_not_quantize=True).sample
    if decoded.shape != padded.shape or not torch.isfinite(decoded).all():
        raise RuntimeError("自编码器重建尺寸不符或存在非有限像素。")
    # Match the reference 8-bit PNG round trip without writing the input to disk.
    reconstruction = (decoded[:, :, :height, :width] / 2 + 0.5).clamp(0, 1)
    return (reconstruction * 255).floor() / 255, list(reversed(padded.shape[-2:]))


class AeroBlade:
    """Load once for repeated measurements. No optional dependencies in the base path."""

    def __init__(self, models=("sd1",), device="cpu", max_side=512):
        if not models or isinstance(models, str) or len(set(models)) != len(models):
            raise ValueError("请指定至少一个不重复的自编码器。")
        if not isinstance(max_side, int) or max_side < 16:
            raise ValueError("--aeroblade-max-side 至少为 16。")
        try:
            import lpips
            import torch
            from diffusers import AutoencoderKL, VQModel
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError("请先安装匹配的 PyTorch、torchvision 和 requirements-aeroblade.txt。") from exc
        if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("AEROBLADE 设备不可用，请检查环境或指定 --aeroblade-device cpu。")
        self.device = device
        self.max_side = max_side
        self.encoders = []
        for name in models:
            meta, ae = _load_ae(name, AutoencoderKL, VQModel)
            if ae.config.in_channels != 3 or ae.config.out_channels != 3:
                raise ValueError("AEROBLADE 仅支持三通道 RGB 自编码器。")
            self.encoders.append(
                (meta, ae.to(device=device, dtype=torch.float32).eval().requires_grad_(False))
            )
        if len({m["name"] for m, _ in self.encoders}) != len(models):
            raise ValueError("自编码器名称重复，请分开测量。")
        self.metric = (
            lpips.LPIPS(net="vgg", version="0.1", spatial=False, verbose=False)
            .eval()
            .requires_grad_(False)
            .to(device)
        )

    def measure(self, image):
        import torch

        rgb = _prepare(image, self.max_side)
        with torch.inference_mode():
            x = (
                torch.from_numpy(np.array(rgb))
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=self.device, dtype=torch.float32)
                / 255
            )
            results = []
            for meta, ae in self.encoders:
                rec, padded_size = _reconstruct(ae, x, torch)
                # retPerLayer is zero-indexed, so index 1 denotes lpips_vgg_2.
                _, layers = self.metric(x, rec, normalize=True, retPerLayer=True)
                error = float(layers[1].item())
                if not math.isfinite(error):
                    raise RuntimeError("LPIPS 测量结果不是有限值。")
                results.append({**meta, "padded_size": padded_size, "error": error})
        best = min(results, key=lambda row: row["error"])
        return dict(
            metric="lpips_vgg_2",
            seed=SEED,
            device=self.device,
            max_side=self.max_side,
            original_size=list(image.size),
            measured_size=list(rgb.size),
            models=results,
            min_error=best["error"],
            score=-best["error"],
            best_model=best["name"],
        )
