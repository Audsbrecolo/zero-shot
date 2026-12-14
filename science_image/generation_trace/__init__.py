"""CPU-only, training-free measurements for the paper-figure review stage."""

from collections import Counter, defaultdict

import numpy as np

from . import (
    autocorrelation_tool,
    frequency_tool,
    noise_residual_tool,
    patch_statistics_tool,
    semantic_mask_tool,
)
from . import trace_reliability_tool as reliability


def _inspect(gray, mask, box):
    x, y, u, v = box
    patch = {"box": box}
    # Reject the whole crop instead of creating a sharp boundary by filling a mask.
    if mask[y:v, x:u].any():
        return {**patch, "excluded": "masked"}
    pixels = gray[y:v, x:u]
    patch["statistics"] = patch_statistics_tool.measure(pixels)
    reason = reliability.exclude(patch["statistics"])
    if reason:
        return {**patch, "excluded": reason}
    residual, patch["residual"] = noise_residual_tool.extract(pixels)
    if patch["residual"]["std"] < reliability.LIMITS["min_residual_std"]:
        return {**patch, "excluded": "weak_residual"}
    freq = frequency_tool.measure(residual)
    ac = autocorrelation_tool.measure(residual)
    if freq is None or ac is None:
        return {**patch, "excluded": "no_signal"}
    return {**patch, "frequency": freq, "autocorrelation": ac}


def _candidate(index, patch, mode):
    freq, ac = patch["frequency"], patch["autocorrelation"]
    note = (
        "未使用角色定位的遮罩，尤其要核对文字和网格。" if mode == "pixel_only" else "遮罩可能漏掉绘图元素。"
    )
    return {
        "id": f"T{index}",
        "role": "generation_trace",
        "region": f"TRACE{index}",
        "location": f"原图像素框 {patch['box']}",
        "finding": (
            f"局部残差有重复结构，平移取样后仍见相近频峰。频率 {freq['peak_xy']} 周期/像素，"
            f"峰值比 {freq['peak_ratio']}，偏移 {ac['lag_xy']} 像素处自相关 {ac['peak']}。"
        ),
        "alternative": note + "规则纹理、栅格化、缩放和压缩都可能产生这种结构，无法据此确定来源。",
        "direction": "neutral",
    }


def measure(image, info=None, *, aeroblade=None):
    """Measure the oriented image at native resolution. Never read labels or paths."""
    mask, mask_info = semantic_mask_tool.build(image, info or {})
    gray = np.asarray(image.convert("L"))
    patches, stable = [], []
    excluded = Counter()
    radial = defaultdict(list)
    for box in patch_statistics_tool.boxes(*image.size):
        patch = _inspect(gray, mask, box)
        patches.append(patch)
        if "excluded" in patch:
            excluded[patch["excluded"]] += 1
            continue
        side = box[2] - box[0]
        radial[side].append(patch["frequency"].pop("radial_power"))
        if not reliability.prominent(patch):
            patch["check"] = "below_threshold"
            continue
        shifted = reliability.shifted(box, image.size)
        if not shifted:
            patch["check"] = "no_shift_available"
            continue
        repeat = _inspect(gray, mask, shifted)
        patch["shifted"] = repeat
        if "excluded" in repeat:
            patch["check"] = "shift_excluded"
            continue
        repeat["frequency"].pop("radial_power")
        if not reliability.prominent(repeat) or not reliability.same_peak(patch, repeat):
            patch["check"] = "unstable"
            continue
        patch["check"] = "stable"
        stable.append(patch)

    selected = reliability.select(stable)
    candidates = [_candidate(i, p, mask_info["mode"]) for i, p in enumerate(selected, 1)]
    details = {e["region"]: p["box"] for e, p in zip(candidates, selected, strict=True)}
    scales = {
        str(k): {"measured": len(v), "mean_radial_power": np.mean(v, axis=0).round(8).tolist()}
        for k, v in radial.items()
    }
    report = {
        "status": "review" if candidates else ("no_stable_pattern" if scales else "insufficient_texture"),
        "size": list(image.size),
        "mask": mask_info,
        "limits": dict(reliability.LIMITS),
        "summary": {
            "sampled": len(patches),
            "measured": len(patches) - sum(excluded.values()),
            "excluded": dict(excluded),
            "stable": len(stable),
            "candidates": len(candidates),
        },
        "scales": scales,
        "patches": patches,
        "details": details,
        "candidates": candidates,
    }
    if aeroblade is not None:
        # Reconstruct the entire RGB figure. Mask boundaries would change the distance.
        result = aeroblade.measure(image)
        report["aeroblade"] = result
        report["texture_status"] = report["status"]
        report["status"] = "review"
        report["summary"]["texture_candidates"] = len(candidates)
        w, h = result["measured_size"]
        candidates.append(
            {
                "id": "T_AE",
                "role": "generation_trace",
                "region": "ALL",
                "location": "整幅插图",
                "finding": (
                    f"AEROBLADE 对整图按 {w}×{h} 像素测量，{len(result['models'])} 个自编码器"
                    f"的最小 LPIPS-VGG 第二层重建误差为 {result['min_error']:.7g}。"
                ),
                "alternative": "图表留白、简单几何、重采样及压缩都会影响误差。无校准阈值，不能从误差判断来源。",
                "direction": "neutral",
            }
        )
        report["summary"]["candidates"] = len(candidates)
    return report
