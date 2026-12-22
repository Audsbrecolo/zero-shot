"""Four fixed examiners. Keep the tool names stable across old and new reports."""

from .evidence import pack
from .paper import PAPER_ROLES

ROLES = {
    "encoding": (
        "科学逻辑一致性",
        "核对数值、单位、坐标轴、图例、标注和面板之间的科学约束。写清可见前提和算式，"
        "不能从领域常识补造未给出的数据。"
        + PAPER_ROLES["encoding"][1]
        + PAPER_ROLES["panels"][1],
        (0, 1, 2, 3),
    ),
    "connections": (
        "几何与拓扑一致性",
        "核对重复形状、节点、箭头端点、线宽及曲线连续性。比较相同功能的实体，排除遮挡和刻意的形状差异。"
        + PAPER_ROLES["connections"][1],
        (0, 1, 2, 3),
    ),
    "notation": (
        "渲染一致性",
        "比较同图中重复符号、字体轮廓、边缘和抗锯齿。先确定两处是否应由同一方式绘制。"
        "形状近邻不一定是同一个字符。区分笔画变化与不同字符、字号、亚像素偏移、重采样和压缩。"
        "原图指标和四种扰动只描述重复性与敏感性，不是概率。"
        + PAPER_ROLES["notation"][1],
        (0, 1, 2, 3),
    ),
    "generation_trace": (
        "底层生成痕迹",
        (
            "对照局部纹理、平坦区颜色、噪声残差和频谱。只引用实际提供的读数，未测量时不能声称有频峰或重建误差。"
            "检查取样是否混入文字、曲线、网格、自然重复纹理或拼版。所有观察限 neutral。"
        ),
        (0, 1, 2, 3),
    ),
}

VERIFY = (
    " 渲染数值仅描述同图重复程度。区分形状近邻与确为同一字形，边缘示例不能代表所有线。"
    "核对 render 记录要引用对应的 origin_fact，检查不同字号、像素相位、压缩、重采样和对照变化。"
    "无法仅凭大小、为零或缺失推断来源。若提出来源倾向，需另有可见的局部机制与同图对照。"
    "对 real 也须排查生成或二次编辑等竞争解释。仅确认测量时 direction=neutral、alternative_status=na。"
    "底层频谱、颜色和重建误差只作辅助。"
    " numeric 数值约束由程序计算，不得改写。differences 是各组柱数减去图例色块数，非零即不等。"
    "all_pixels_equal=false 表明两框灰度不全等。复查分组、堆叠、局部字体或缩放等前提，"
    "能排除替代解释时标 ruled_out 并说明具体依据，仍不确定则标 unresolved。"
    "研究内容涉及 AI 和图像制作来源是不同问题。"

)


def render_facts(data):
    """The q10 and median describe populations. Examples are separate, locatable readings."""
    for name, rows, metric, count in (
        ("repeat", "pairs", "repeat_score_x1000", "comparable_regions"),
        ("edge", "windows", "edge_std", "edge_count"),
    ):
        key = data[name + "_example"]
        if key is None:
            continue
        value = dict(
            kind=name,
            **{metric: data[metric], count: data[count]},
            controls={
                mode: {metric: m[metric], count: m[count]}
                for mode, m in data["controls"].items()
            },
        )
        example = next(r for r in data[rows] if r["id"] == key)
        value.update(example)
        if name == "repeat":
            value["fixed40_score_x1000"] = data["fixed40"]["repeat_score_x1000"]
            for side in ("first", "second"):
                value[side] = {"box": example[side]}
        yield f"notation.0.render.{name}", value


def trace_facts(trace):
    patches = {tuple(p["box"]): p for p in trace["patches"]}
    for e in trace["candidates"]:
        if e["id"] == "T_AE":
            value = {
                "box": [0, 0, *trace["size"]],
                "min_error": trace["aeroblade"]["min_error"],
            }
        else:
            box = trace["details"][e["region"]]
            patch = patches[tuple(box)]
            value = {
                "box": box,
                "residual": patch["residual"],
                "frequency": patch["frequency"],
                "autocorrelation": patch["autocorrelation"],
                "shifted_box": patch["shifted"]["box"],
                "shifted_frequency": patch["shifted"]["frequency"],
            }
        yield "generation_trace.0.trace." + e["id"], value


def measure_trace(image, info, aeroblade):
    import numpy as np

    from . import generation_trace

    trace = generation_trace.measure(image, info, aeroblade=aeroblade)
    # Keep even the texture-rejected patches for colour diagnostics. Skip masks.
    for n, p in enumerate(trace["patches"], 1):
        p["id"] = f"P{n}"
        if (
            p.get("excluded") != "low_texture"
            or p["statistics"]["line_fraction"] > trace["limits"]["max_line_fraction"]
        ):
            continue
        rgb = np.asarray(image.crop(p["box"]), dtype=np.float32).reshape(-1, 3)
        p["color"] = {
            "mean": rgb.mean(axis=0).round(3).tolist(),
            "std": rgb.std(axis=0).round(3).tolist(),
        }
    trace["summary"]["color_patches"] = sum("color" in p for p in trace["patches"])
    return trace


def extra(views, role, images):
    """Give the examiner original crops. Raw measurements stay in the report."""
    seeds = []
    details = {}
    if role == "notation":
        r = views.info["rendering"]
        facts = dict(render_facts(r))
        summary = {
            k: v
            for k, v in r.items()
            if k not in ("pairs", "windows", "controls", "fixed40")
        }
        for key, v in facts.items():
            if v["kind"] == "repeat":
                boxes = [v["first"]["box"], v["second"]["box"]]
                finding = (
                    f"原图 {r['comparable_regions']} 个可比区域，最近邻余弦距离 Q10×1000 为 "
                    f"{r['repeat_score_x1000']:.7g}。邻近该分位的 {v['id']} 与 {v['neighbor']} "
                    f"距离 {v['distance']:.7g}，需核查两处是否属于同类对象。"
                )
                delta = v["raw_gray"]
                if delta is not None:
                    finding += (
                        f" 等尺寸原始框灰度相同 {delta['equal']}/{delta['pixels']}，"
                        f"平均绝对差 {delta['mean_abs']:.4g}，最大差 {delta['max_abs']}。"
                    )
                alternative = "不同字符或图元、字形分割、字号、亚像素位置或压缩。"
                details["REPEAT"] = boxes
            else:
                boxes = [v["box"]]
                finding = (
                    f"原图 {r['edge_count']} 个强边缘窗口的灰度差标准差中位数为 "
                    f"{r['edge_std']:.7g}。示例 {v['id']} 的标准差为 {v['std']:.7g}。"
                )
                alternative = "斜线、渐变、纹理、抗锯齿、缩放及压缩均会影响边缘。"
                details["EDGE"] = boxes
            seeds.append(
                {
                    "region": "ALL",
                    "location": f"原图像素框 {boxes}",
                    "comparison_boxes": boxes,
                    "finding": finding,
                    "alternative": alternative,
                    "direction": "neutral",
                    "origin_fact": key,
                }
            )
    elif role == "generation_trace":
        trace = views.info[role]
        facts = dict(trace_facts(trace))
        details.update({k: [box] for k, box in trace["details"].items()})
        summary = dict(status=trace["status"], **trace["summary"])
        colors = [
            {k: p[k] for k in ("id", "box", "color")}
            for p in trace["patches"]
            if "color" in p
        ]
        summary["color_examples"] = colors[:3]
        for e in trace["candidates"]:
            seed = {k: v for k, v in e.items() if k not in ("id", "role")}
            seed["origin_fact"] = "generation_trace.0.trace." + e["id"]
            if e["region"] in details:
                seed["comparison_boxes"] = details[e["region"]]
            seeds.append(seed)
    else:
        return "", seeds
    if details:
        from .views import contact_sheet

        crops = []
        for k, boxes in details.items():
            views.boxes[k] = [tuple(b) for b in boxes]
            for n, box in enumerate(boxes, 1):
                patch = views.image.crop(box)
                scale = min(12, 192 // max(patch.size))
                if scale > 1:
                    patch = patch.resize(
                        (scale * patch.width, scale * patch.height), resample=0
                    )
                crops.append((f"{k} {n}", patch))
        images.append(contact_sheet(crops, side=448, labels=False))
    return (
        "\n工具读数及原图局部对照，null 为不可测，框为原图像素坐标。小框按最近邻放大显示，示例编号只用于对照，region 沿用上方选项。"
        + pack({"summary": summary, "facts": facts, "examples": details})
    ), seeds
