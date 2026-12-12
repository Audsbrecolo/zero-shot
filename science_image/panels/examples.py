"""Synthetic panel planning and evidence targets. No benchmark images or source labels."""

import json
import random

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..paper import PAPER_ROLES, paper_tiles
from ..prompts import expert_prompt
from ..views import REGIONS, contact_sheet, measure_whitespace
from . import PLANNER, evidence_prompt, measure, plan

CASES = (
    "grid",
    "gap",
    "duplicate_index",
    "swap",
    "overlap",
    "partial",
    "rotated",
    "mirror",
    "zoom",
    "wrong_zoom",
    "mask",
    "shift",
    "legend",
    "control",
    "shared",
    "irregular",
    "empty",
    "reference",
    "column_order",
    "other",
)


def _texture(rng, size):
    im = Image.new("RGB", (size, size), rng.choice(("#9fb7c8", "#b2bea2", "#c2a999")))
    pen = ImageDraw.Draw(im)
    for _ in range(105):
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.randrange(2, 10)
        color = tuple(rng.randrange(25, 235) for _ in range(3))
        pen.ellipse((x - r, y - r, x + r, y + r), fill=color, outline="#2b3140")
    return im


def render(index, seed=42):
    rng = random.Random(seed + index)
    case = CASES[index % len(CASES)]
    n = rng.randrange(160, 205, 4)
    margin = rng.randint(28, 48)
    spacing = rng.randint(22, 48)
    two_rows = case in (
        "grid",
        "gap",
        "duplicate_index",
        "swap",
        "control",
        "irregular",
        "empty",
        "column_order",
    )
    w = 2 * margin + 2 * n + spacing
    h = 2 * (n + 64) if two_rows else n + 94
    image = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", rng.randint(17, 21))
    except OSError:
        font = ImageFont.load_default(size=18)
    x, y = margin, 46
    u, v = w - margin - n, n + 110
    panels = []
    focus = None

    def norm(b):
        return [round(1000 * z / s) for z, s in zip(b, (w, h, w, h), strict=True)]

    def panel(patch, left, top, role="unknown", label=None, swatch=None):
        right, bottom = left + patch.width, top + patch.height
        image.paste(patch, (left, top))
        if label:
            width = round(draw.textlength(label, font=font))
            tx = left + (patch.width - width) // 2
            draw.text((tx, top - 29), label, font=font, fill="black", anchor="lt")
            if swatch:
                draw.rectangle((tx - 22, top - 29, tx - 6, top - 14), fill=swatch)
        panels.append(dict(role=role, box=norm([left, top, right, bottom])))

    a, b = _texture(rng, n), _texture(rng, n)
    kind, tools = "grid", ["consistency"]
    alt = "需核对编号、裁剪边界和正常排版。"
    facts = []
    if case == "other":
        draw.line((x, h - 20, w // 2, 24, w - 30, h - 50), fill="blue", width=3)
        kind, tools = "other", []
    elif case in ("grid", "gap", "duplicate_index", "irregular", "empty", "column_order"):
        panel(a, x, y, label="(a)")
        panel(b, u, y, label="(c)" if case == "column_order" else "(b)")
        panel(_texture(rng, n), x, v, label="(b)" if case in ("duplicate_index", "column_order") else "(c)")
        if case not in ("gap", "irregular"):
            panel(
                Image.new("RGB", (n, n), "white") if case == "empty" else _texture(rng, n), u, v, label="(d)"
            )
        if case == "irregular":
            panel(_texture(rng, n // 2), u + n // 4, v + n // 4, label="(d)")
        if case == "grid":
            tools = ["layout", "label"]
        facts.append(
            {
                "grid": "四幅子图按两行两列排列，编号从 (a) 到 (d)。",
                "column_order": "面板编号先从上到下再从左到右，符合按列阅读的顺序。",
                "gap": "右下网格没有面板主体，可能为有意留白。",
                "empty": "右下 (d) 下方呈白色，可能是空掩膜。",
                "irregular": "右下子图尺寸较小，可能为不同层级的示例。",
                "duplicate_index": "右上和左下两处均标有 (b)。",
            }[case]
        )
    elif case in ("swap", "control"):
        kind = "comparison"
        panel(a, x, y, "input", "Input")
        panel(b if case == "swap" else a, u, y, "output", "Output")
        panel(b, x, v, "input", "Input")
        panel(a if case == "swap" else b, u, v, "output", "Output")
        if case == "swap":
            facts = ["左上输入图与右下输出图内容相同。", "左下输入图与右上输出图内容相同。"]
            alt = "可能按列重新排序，需确认同一行是否约定为同一样本。"
        else:
            facts = ["上排输入与输出相同。", "下排输入与输出相同。"]
            alt = "基线或恒等处理可能保留输入内容。"
    elif case == "reference":
        kind, tools = "comparison", ["correspondence"]
        panel(a, x, y, "baseline", "Baseline")
        panel(a.resize((n // 4, n // 4)).resize((n, n)), u, y, "gt", "GT")
        facts = ["左图标为 Baseline，右图标为 GT，同一行的两图可对照。"]
        alt = "参考图与算法输出的清晰度可以不同。"
    elif case in ("mask", "shift"):
        kind = "mask"
        a = Image.new("RGB", (n, n), "#405068")
        b = Image.new("RGB", (n, n), "black")
        for patch, dx in ((a, 0), (b, n // 5 if case == "shift" else 0)):
            ImageDraw.Draw(patch).ellipse((n // 4 + dx, n // 4, 3 * n // 4 + dx, 3 * n // 4), fill="white")
        panel(a, x, y, "input", "Input")
        panel(b, u, y, "mask", "Mask")
        tools = ["registration"]
        facts = [
            "右图掩膜相对左图圆形主体向右偏移。" if case == "shift" else "右图掩膜与左图圆形主体位置相符。"
        ]
        alt = "分割模型误差或坐标变换也能导致偏移。"
    elif case in ("zoom", "wrong_zoom"):
        kind = "zoom"
        side = n // 2
        start = n // 8
        actual = start if case == "zoom" else n - start - side
        b = a.crop((actual, actual, actual + side, actual + side)).resize((n, n))
        ImageDraw.Draw(a).rectangle(
            (start - 2, start - 2, start + side + 1, start + side + 1), outline="red", width=2
        )
        focus = norm([x + start, y + start, x + start + side, y + start + side])
        panel(a, x, y, "input", "Input")
        panel(b, u, y, "zoom", "Zoom")
        facts = [
            "右图细节与左图红框内区域吻合。"
            if case == "zoom"
            else "右图更接近左图右下区域，与所示红框位置不同。"
        ]
        alt = "复核边框、选区偏差及图像缩放。"
    elif case == "legend":
        kind = "mixed"
        panel(a, x, y, label="Target", swatch="#c91612")
        panel(b, u, y, label="Target", swatch="#1254bc")
        facts = ["两个 Target 标题左边的色块分别为红色和蓝色。"]
        alt = "不同面板可能使用独立图例。"
    elif case == "overlap":
        kind = "mixed"
        panel(a, x, y)
        panel(b, x + 3 * n // 4, y + 25)
        facts = ["右侧子图部分覆盖左侧子图。"]
        alt = "内嵌面板和说明图可采用重叠布局。"
    else:
        tools = ["region_match"]
        if case == "partial":
            b.paste(a.crop((12, 12, n // 2 + 12, n // 2 + 12)), (n // 3, n // 3))
        elif case == "rotated":
            b = a.transpose(Image.Transpose.ROTATE_90)
        elif case == "mirror":
            b = ImageOps.mirror(a)
        else:
            b = a.copy()
        panel(a, x, y, label="Input" if case == "shared" else "(a)")
        panel(b, u, y, label="Input" if case == "shared" else "(b)")
        facts = [
            {
                "shared": "左右两处均标为 Input，内容相同。",
                "mirror": "左右图像呈水平镜像关系。",
                "rotated": "右图与左图逆时针旋转九十度后的内容相符。",
                "partial": "左图左上区域与右图中部有相同局部结构。",
            }[case]
        ]
        alt = "可能是共享参考样本、增强示例或同一对象的不同视图。"
    p = plan(dict(kind=kind, panels=panels, focus=focus, tools=tools))
    region = "ALL"
    if case in ("partial", "mirror", "rotated", "mask", "shift", "overlap"):
        region = "PANELS"
    elif case == "gap":
        region = "GAP"
    observations = [
        dict(
            region=region,
            location="两行面板" if two_rows else "左右面板",
            finding=f,
            direction="neutral",
            alternative=alt,
        )
        for f in facts
    ]
    return (
        image,
        p,
        dict(
            checked="已核对面板位置和内容对应关系。" if facts else "无可比较子图。", observations=observations
        ),
    )


def pairs(index, seed=42):
    im, p, evidence = render(index, seed)
    yield [im], PLANNER, p
    result = measure(im, p)
    _, task, extra = PAPER_ROLES["panels"]
    tiles = paper_tiles(*im.size)
    names = [f"Z{i + 1}" for i in extra]
    images = [im, contact_sheet([(f"panels {k} 1", im.crop(tiles[k][0])) for k in names], side=448)]
    if result["details"]:
        names.extend(result["details"])
        images.append(
            contact_sheet(
                [
                    (f"panels {k} {i + 1}", im.crop(b))
                    for k, boxes in result["details"].items()
                    for i, b in enumerate(boxes)
                ],
                side=448,
            )
        )
    prompt = expert_prompt("panels", list(REGIONS) + names, task) + evidence_prompt(result)
    prompt += "\n近白像素占比和近空网格面积占比（百分数）：" + json.dumps(measure_whitespace(im))
    prompt += " Z 表示从原图按位置取出的局部，编号只供定位。每条观察应指出能看清的具体对象。"
    yield images, prompt, evidence
