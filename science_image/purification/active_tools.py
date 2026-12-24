"""Bounded, question-specific remeasurement. No file names, labels or model-specified commands."""

import subprocess

import cv2
import numpy as np
from PIL import Image, ImageOps

from .. import probes, rendering, instruments
from ..encoding import ocr_tool
from ..generation_trace import (
    frequency_tool,
    noise_residual_tool,
    patch_statistics_tool,
    trace_reliability_tool,
)
from .grounding import QUOTED, stop_reason

TASKS = {
    "repeat": "复查分割阈值变化后小图形的轮廓和可比性。不能把最近邻等同于同一字符。",
    "edge": "核查局部直边、抗锯齿及线段类型，无需识字。单个窗口不能代表全图。",
    "bar_count": "重查柱组、图例色块、堆叠与遮挡。检查分割是否混入其他子图。",
    "empty_tip": "检查尖端前方是否有浅色目标、虚线或文字。",
    "empty_ring": "检查椭圆外环是否有浅色线条，孤立节点可能是图例。",
    "ocr": "独立逐字读取框内可见内容，不从上下文补齐。",
    "trace": "核查邻近图块的纹理、网格、字符与压缩干扰。",
}


def plan(item, issues, turn):
    kind = item.get("numeric", {}).get("kind")
    if kind not in TASKS:
        kind = "trace" if item["role"] == "generation_trace" else "ocr"
    # Preserve signed perturbation tests. Check a misplaced text anchor directly
    # when there is no directional instrument to remeasure.
    if "location" in issues and kind != "trace" and not item.get("numeric", {}).get("score"):
        kind = "ocr"
    question = TASKS[kind]
    if "reading" in issues or "localize" in issues:
        question += "逐格描述可见对象及边界，只依据框内像素。"
    if "alternative" in issues:
        question += "指出可检验的正常解释及相应位置，区分观察与推测。"
    # Only controlled variants of the same check are comparable.
    variants = {
        "repeat": (144, 176),
        "edge": (24, 36),
        "bar_count": (14, 18),
        "empty_tip": (195, 215),
        "empty_ring": (205, 220),
        "ocr": ("enlarge", "otsu"),
        "trace": ("horizontal", "vertical"),
    }
    return dict(
        id=item["id"],
        role=item["role"],
        issues=list(issues),
        tool=kind,
        variant=variants[kind][turn - 1],
        question=question,
        round=turn,
        origin=item.get("origin_fact"),
        boxes=item["boxes_xyxy"],
    )


def render_status(old, score):
    if score is None:
        return "inconclusive"
    if not old:
        return "measured"
    if score == 0:
        return "neutral"
    return "confirmed" if score * old > 0 else "unstable"


def stop_after_first(proof, decision, history):
    """Skip redundant rereads while retaining conflict and sensitivity checks."""
    issues = set(decision["issues"])
    if "conflict" in issues:
        return None
    if proof["status"] in ("unavailable", "unstable"):
        return "tool_" + proof["status"]
    if decision.get("instrument_score") or issues & {"location", "numeric", "tool", "localize"}:
        return None
    if len(history) < 2 or any(
        e["reading"].get("unavailable") or e["review"].get("unavailable") for e in history
    ):
        return None
    if proof["status"] == "located" and not issues.intersection({"reading", "alternative"}):
        return "anchor_located"
    if proof["status"] in ("confirmed", "located", "measured"):
        if (history[-1]["reading"] == history[-2]["reading"]
                and stop_reason(history, decision) == "no_new_information"):
            return "no_new_information"
    return None


def render_test(image, kind, threshold, check):
    """Vary extraction, never compare a new threshold against a stale control."""
    metrics = {}
    for mode, gray in rendering._variants(np.asarray(image.convert("RGB"))):
        if mode == "jpeg90":
            continue
        if kind == "repeat":
            row = rendering._repeat(gray, None, threshold=threshold)
            metrics[mode] = dict(
                repeat_score_x1000=row["repeat_score_x1000"], comparable_regions=row["comparable_regions"]
            )
        else:
            samples = np.fromiter(rendering._blocks(gray, False, t=threshold), dtype=float)
            metrics[mode] = dict(
                edge_std=float(np.median(samples)) if samples.size else None, edge_count=len(samples)
            )
    score, rule = instruments.contrast(metrics["native"], metrics, check["metric"])
    status = render_status(check.get("score"), score)
    return dict(status=status, score=score, rule=rule, readings=metrics)


def bar_test(image, threshold, check, box):
    small = image.copy()
    small.thumbnail((1800, 1800))
    result = probes._bars(np.asarray(small.convert("RGB")), threshold)
    if not result:
        return dict(status="inconclusive", reason="segmentation_missing")
    target = [round(n * image.size[i % 2] / small.size[i % 2]) for i, n in enumerate(result["box"])]
    x, y, u, v = target
    a, b, c, d = box
    overlap = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
    same = overlap >= 0.5 * max((u - x) * (v - y), (c - a) * (d - b))
    counts, legend = result["counts"], len(result["legend"])
    match = counts == check["counts"] and legend == check["legend"]
    return dict(
        status=("confirmed" if match else "unstable") if same else "inconclusive",
        box=target,
        counts=counts,
        legend=legend,
        same_region=same,
    )


def geometry(image, kind, threshold, source):
    # Read the precise program-generated sampling zone, never the model's guessed node.
    box = source.get("empty_box" if kind == "empty_tip" else "box")
    if not box:
        return dict(status="inconclusive", reason="no_sampling_region")
    rgb = np.asarray(image.crop(box).convert("RGB"))
    ink = rgb.min(2) < threshold
    if kind == "empty_ring":
        x, y, u, v = source["oval"]
        yy, xx = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
        radius = ((xx + box[0] - (x + u - 1) / 2) / max(1, (u - x) / 2)) ** 2 + (
            (yy + box[1] - (y + v - 1) / 2) / max(1, (v - y) / 2)
        ) ** 2
        ink = (ink | (np.ptp(rgb, axis=2) > 24)) & (radius > 1.22**2) & (radius < 1.62**2)
    count = int(ink.sum())
    components = cv2.connectedComponentsWithStats(ink.astype(np.uint8))[2]
    largest = int(max(components[1:, 4], default=0))
    return dict(
        status="confirmed" if not count else "unstable" if largest >= 4 else "inconclusive",
        box=box,
        ink_pixels=count,
        largest_component=largest,
    )


def text_test(image, item, variant):
    tokens = []
    expected = set(QUOTED.findall(item["finding"]))
    if item.get("anchor"):
        expected.add(item["anchor"])
    for box in item["boxes_xyxy"][:2]:
        x, y, u, v = box
        crop = image.crop(box).convert("L")
        width, height = crop.size
        scale = min(3.0, 1600 / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        crop = crop.resize(size, Image.Resampling.LANCZOS)
        if variant == "otsu":
            crop = Image.fromarray(
                cv2.threshold(np.asarray(crop), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            )
        crop = ImageOps.expand(crop, 8, 255)
        for token in ocr_tool.extract(crop.convert("RGB"), "tesseract", preserve_raw=True):
            if token["confidence"] < 0.8:
                continue
            a, b, c, d = token["box"]
            rect = [
                max(x, x + round((a - 8) * width / size[0])),
                max(y, y + round((b - 8) * height / size[1])),
                min(u, x + round((c - 8) * width / size[0])),
                min(v, y + round((d - 8) * height / size[1])),
            ]
            if rect[2] > rect[0] and rect[3] > rect[1]:
                tokens.append(dict(text=token["text"], box=rect, confidence=token["confidence"]))
    tokens.sort(key=lambda t: (t["text"] not in expected, -t["confidence"]))
    tokens = tokens[:16]
    hits = sorted(expected.intersection(t["text"] for t in tokens))
    return dict(
        status="located" if hits else "measured" if tokens else "inconclusive", tokens=tokens, hits=hits
    )


def trace_test(image, box, variant):
    x, y, u, v = box
    side = min(128, u - x, v - y)
    if side < 16:
        return dict(status="inconclusive", reason="small_patch")
    a, b = (x + u - side) // 2, (y + v - side) // 2
    axis = int(variant == "vertical")
    pos = [a, b]
    step = max(1, side // 4)
    for delta in (step, -step):
        if 0 <= pos[axis] + delta <= image.size[axis] - side:
            pos[axis] += delta
            break
    else:
        return dict(status="inconclusive", reason="no_distinct_patch")
    x, y = pos
    target = [x, y, x + side, y + side]
    gray = np.asarray(image.crop(target).convert("L"))
    reason = trace_reliability_tool.exclude(patch_statistics_tool.measure(gray))
    if reason:
        return dict(status="inconclusive", box=target, reason=reason)
    residual, stats = noise_residual_tool.extract(gray)
    peak = frequency_tool.measure(residual)
    return dict(
        status="measured" if peak else "inconclusive",
        box=target,
        residual=stats,
        peak_xy=peak["peak_xy"] if peak else None,
        peak_ratio=peak["peak_ratio"] if peak else None,
    )


def acquire(image, item, request, original):
    kind, variant = request["tool"], request["variant"]
    check = item.get("numeric", {})
    box = request["boxes"][0]
    if kind in ("repeat", "edge"):
        result = render_test(image, kind, variant, check)
    elif kind == "bar_count":
        result = bar_test(image, variant, check, box)
    elif kind in ("empty_tip", "empty_ring"):
        result = geometry(image, kind, variant, original)
    elif kind == "trace":
        result = trace_test(image, box, variant)
    else:
        try:
            result = text_test(image, item, variant)
        except (FileNotFoundError, subprocess.SubprocessError) as exc:
            result = dict(status="unavailable", reason=type(exc).__name__)
    return dict(**request, **result, ref=f"{item['role']}.{request['round']}.supp.{item['id']}")


def collect(image, items, feedback, records, turn, progress):
    out = {}
    for item in items:
        key = item["id"]
        request = plan(item, feedback[key]["issues"], turn)
        original = records[item["role"], 0]["facts"].get(request["origin"], {}).get("value", {})
        progress(f"主动补证 {turn}.{key} {request['tool']} {request['variant']}")
        out[key] = acquire(image, item, request, original)
    return out


def visible(proof):
    """Hide signed directions and scores during review. Bind these measurements automatically."""
    return {k: v for k, v in proof.items() if k not in ("score", "rule", "ref", "origin", "issues")}


def positions_with_hits(positions, proofs):
    """A fresh, in-crop hit can resolve a stale outside-only flag, never prove provenance."""
    result = dict(positions)
    for proof in proofs:
        for word in proof.get("hits", []):
            hits = [
                dict(ref=proof["ref"], box=t["box"], inside=True)
                for t in proof["tokens"]
                if t["text"] == word
            ]
            if hits:
                result[word] = dict(status="overlap", hits=result.get(word, {}).get("hits", []) + hits)
    return result


def apply(proofs, assessment, effective):
    """Independent checks may cap or veto a vote, never mint additional votes."""
    if not proofs:
        return
    assessment["supplement_refs"] = [p["ref"] for p in proofs]
    # Retain the existing exclusion flag consumed by both adjudication paths.
    # A neutral retest permits one more check, but cannot certify robustness.
    changes = {p["tool"] for p in proofs if p["status"] == "unstable"}
    neutral = any(p["status"] == "neutral" for p in proofs)
    assessment["supplement_unstable"] = bool(changes or neutral)
    if changes:
        assessment["supplement_change"] = "reversed" if changes & {"repeat", "edge"} else "changed"
    elif neutral:
        assessment["supplement_change"] = "neutral"
    scores = [p["score"] for p in proofs if p["status"] == "confirmed" and p.get("score")]
    assessment["supplement_cap"] = min(map(abs, scores)) if scores else None
    if assessment["supplement_unstable"]:
        if assessment["status"] != "drop":
            assessment["status"] = "unsure"
        if "tool" not in assessment["issues"]:
            assessment["issues"].append("tool")
        assessment.update(direction="neutral", reward=0.0, instrument_vote=False, discrimination=0.0)
        effective["direction"] = "neutral"
    elif scores and assessment.get("instrument_vote"):
        assessment["discrimination"] = min(assessment["discrimination"], 0.5 * assessment["supplement_cap"])
        assessment["reward"] = min(
            assessment["reward"], round(assessment["reliability"] * assessment["discrimination"], 6)
        )


def diagnostics(reading, proofs):
    """Descriptive checks only. Never turn missing data or an OCR hit into a vote."""
    checks = [p["status"] for p in proofs if p["status"] in ("confirmed", "neutral", "unstable")]
    if not checks:
        state = "untested" if not proofs else "unverified"
    elif "unstable" in checks:
        state = "unstable"
    elif "neutral" in checks:
        state = "neutral"
    else:
        state = "confirmed"
    if reading.get("unavailable"):
        visual = "unavailable"
    else:
        visual = "visible" if reading["visible"] else "unreadable"
    comparable = reading.get("comparability") if visual == "visible" else None
    return dict(
        visual_status=visual,
        measurement_status=state,
        stability_reward=round(checks.count("confirmed") / len(checks), 4) if checks else None,
        comparability_reward={"valid": 1.0, "invalid": 0.0}.get(comparable),
    )


def summarize(proofs):
    return [
        {
            k: v
            for k, v in p.items()
            if k
            in (
                "ref",
                "tool",
                "status",
                "variant",
                "hits",
                "counts",
                "legend",
                "largest_component",
                "ink_pixels",
                "peak_ratio",
                "score",
                "reason",
                "readings",
                "box",
            )
        }
        for p in proofs
    ]
