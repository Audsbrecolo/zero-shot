"""V6-A: frozen DINOv2 probes. No labels, image paths or decision rules here."""

from io import BytesIO

import numpy as np
from PIL import Image

PATCH = 224
SIGMA = 0.05
ALPHA = 0.1
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
VARIANTS = ("original", "jpeg90", "jpeg70", "jpeg50", "resize75")


def degrade(image, variant):
    """Each condition starts from the original RGB image."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == "original":
        return image
    if variant == "resize75":
        size = tuple(max(1, round(n * 0.75)) for n in image.size)
        return image.resize(size, Image.Resampling.BICUBIC)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=int(variant[4:]), subsampling=2)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def square(image, side):
    return np.asarray(image.resize((side, side), Image.Resampling.BICUBIC),
                      dtype=np.float32) / 255.0


def patches(image, grid):
    """Row-major, non-overlapping rescale-and-patchify."""
    x = square(image, PATCH * grid)
    return (x.reshape(grid, PATCH, grid, PATCH, 3).transpose(0, 2, 1, 3, 4)
            .reshape(grid * grid, PATCH, PATCH, 3))


def haar_detail(x):
    """Two-level Haar: remove the 4x4 block-constant projection (LL2)."""
    n, h, w, c = x.shape
    blocks = x.reshape(n, h // 4, 4, w // 4, 4, c)
    return (blocks - blocks.mean(axis=(2, 4), keepdims=True)).reshape(x.shape)


def cosine_pairs(features):
    f = np.asarray(features, dtype=np.float64)
    if f.ndim != 2 or not len(f) or len(f) % 2 or not np.isfinite(f).all():
        raise ValueError("invalid features")
    norms = np.linalg.norm(f, axis=1, keepdims=True)
    if not (norms > 0).all():
        raise ValueError("zero feature")
    a, b = np.split(f / norms, 2)
    return np.clip((a * b).sum(axis=1), -1, 1)


def measure(image, encode, *, grid=4, seed=2026, batch_pairs=8):
    """Use corresponding noise across conditions. Scores increase with sensitivity."""
    if image.mode != "RGB" or grid not in (4, 6) or batch_pairs < 1:
        raise ValueError("expected RGB, grid 4 or 6 and positive batch_pairs")
    full = square(image, PATCH)[None]
    noise = np.random.default_rng(seed).standard_normal(full.shape, dtype=np.float32)
    noisy = np.clip(full + SIGMA * noise, 0, 1)
    parts = patches(image, grid)
    smooth = parts - ALPHA * haar_detail(parts)
    original = np.concatenate((full, parts))
    changed = np.concatenate((noisy, smooth))
    sims = []
    for i in range(0, len(original), batch_pairs):
        batch = slice(i, i + batch_pairs)
        x = np.concatenate((original[batch], changed[batch]))
        features = encode((x - MEAN) / STD)
        if len(features) != len(x):
            raise ValueError("missing feature rows")
        sims.extend(cosine_pairs(features).tolist())
    local = np.array(sims[1:]).reshape(grid, grid)
    return dict(rigid=1 - sims[0], warpad=1 - float(local.mean()),
                patch_cosines=local.tolist())


def encoder(model_id, device, offline):
    import torch
    from transformers import Dinov2Model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        # Force a real kernel launch before loading weights (e.g. sm_120 on old torch).
        x = torch.ones((2, 2), device=device)
        (x @ x).sum().item()
        torch.backends.cuda.matmul.allow_tf32 = False
    model = Dinov2Model.from_pretrained(model_id, local_files_only=offline,
                                        use_safetensors=True).eval().to(device)
    model.requires_grad_(False)

    @torch.inference_mode()
    def encode(x):
        batch = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
        return model(pixel_values=batch).last_hidden_state[:, 0].cpu().numpy()

    return encode, dict(device=device, hidden_size=model.config.hidden_size,
                        revision=getattr(model.config, "_commit_hash", None))
