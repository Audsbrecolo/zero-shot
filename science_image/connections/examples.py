"""Paired planning and inspection examples, generated from diagram geometry alone."""

import math
import random

from PIL import Image, ImageDraw, ImageFont

from ..paper import PAPER_ROLES, paper_tiles
from ..prompts import expert_prompt
from ..views import REGIONS, contact_sheet
from . import PLANNER, evidence_prompt, measure, plan

CASES = (
    "forward",
    "reverse",
    "both",
    "dashed",
    "gap",
    "elbow",
    "split",
    "merge",
    "cross",
    "dot",
    "colors",
    "feedback",
    "curve",
    "other",
)


def render(index, seed=42):
    rng = random.Random(seed + index)
    case = CASES[index % len(CASES)]
    w, h = rng.randrange(560, 721), rng.randrange(320, 411)
    x, y = w // 2, h // 2
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    color = rng.choice(("#143353", "#0057c9", "#157650", "#171717"))
    width = rng.choice([2, 3])
    length = rng.randint(12, 17)
    boxes = []
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default(size=16)

    def node(cx, cy, name):
        b = (cx - 50, cy - 21, cx + 50, cy + 21)
        boxes.append([round(1000 * z / s) for z, s in zip(b, (w, h, w, h))])
        d.rounded_rectangle(b, radius=rng.choice((0, 5)), fill="#f4f9ff", outline="#222222", width=2)
        d.text((cx, cy), name, fill="black", anchor="mm", font=font)

    def head(cx, cy, dx, dy, ink=color):
        a, b = cx - dx * length, cy - dy * length
        r = length // 2
        d.polygon([(cx, cy), (a + dy * r, b - dx * r), (a - dy * r, b + dx * r)], fill=ink)

    kind = "flowchart"
    tools = ["topology"]
    location = "左右两个模块之间"
    alt = "沿箭头尖端判断方向，不假设从左到右。"
    left, right = 124, w - 124
    if case == "other":
        d.line([(50, 20), (50, h - 30), (w - 20, h - 30)], fill="black", width=2)
        d.line([(70, h - 80), (x, 65), (w - 65, y)], fill=color, width=3)
        kind, tools = "other", []
        finding = "数据折线，无模块连接可查。"
    elif case in ("split", "merge"):
        kind = "network"
        node(70, y, "Input" if case == "split" else "Output")
        node(w - 70, y - 80, "A")
        node(w - 70, y + 80, "B")
        d.line((left, y, x, y), fill=color, width=width)
        d.line([(right, y - 80), (x, y - 80), (x, y + 80), (right, y + 80)], fill=color, width=width)
        if case == "split":
            for offset in (-80, 80):
                head(right, y + offset, 1, 0)
            finding = "中间的 T 形分支通向 A 和 B，右侧两条支路均有向右箭头。"
        else:
            head(left, y, -1, 0)
            finding = "两条支路与同一主干相接，主干指向 Output，支路没有独立方向标记。"
        location, alt = "中部 T 形节点", "共用主干可以表示正常分流或汇合。"
    elif case in ("cross", "dot", "colors"):
        kind = "schematic"
        node(70, y, "A")
        node(w - 70, y, "B")
        node(x, 38, "C")
        node(x, h - 38, "D")
        other = "#c02f10" if case == "colors" else color
        d.line((left, y, right, y), fill=color, width=width)
        head(right, y, 1, 0)
        d.line((x, 63, x, h - 63), fill=other, width=width)
        head(x, h - 63, 0, 1, other)
        if case == "dot":
            d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)
        finding = {
            "cross": "水平线与竖线相交，缺少明确连接标记，保留两种解释。",
            "dot": "交叉处存在实心圆点，可能表示连接。",
            "colors": "两种颜色分别沿水平方向和竖直方向延续，支持分开追踪。",
        }[case]
        location, alt = "图中心交叉处", "交叉、跨线和连接点的约定需结合图例复核。"
    else:
        node(70, y, "A")
        node(w - 70, y, "B")
        if case == "gap":
            right -= rng.randint(29, 60)
        if case == "dashed":
            for a in range(left, right - length, 16):
                d.line((a, y, a + 9, y), fill=color, width=width)
            d.line((right - length - 8, y, right - length, y), fill=color, width=width)
        elif case == "elbow":
            d.line(
                [(left, y), (x - 50, y), (x - 50, y - 65), (x + 50, y - 65), (x + 50, y), (right, y)],
                fill=color,
                width=width,
            )
        elif case == "curve":
            d.line(
                [
                    (a, y - round(65 * math.sin(math.pi * (a - left) / (right - left)) ** 2))
                    for a in range(left, right + 1)
                ],
                fill=color,
                width=width,
            )
        else:
            d.line((left, y, right, y), fill=color, width=width)
        if case != "reverse":
            head(right, y, 1, 0)
        if case in ("reverse", "both"):
            head(left, y, -1, 0)
        finding = {
            "reverse": "箭头从 B 指向 A。",
            "both": "两端都有箭头，支持双向连接。",
            "dashed": "多段等间隔虚线由 A 延伸至 B。",
            "gap": "箭头尖端与 B 之间有较大空隙，终点需复核。",
            "feedback": "主路径 A 到 B，上方另有从 B 返回 A 的路径。",
            "curve": "弯曲路径指向 B。",
            "elbow": "连线多次转折后指向 B。",
            "forward": "箭头从 A 指向 B。",
        }[case]
        if case == "feedback":
            kind = "network"
            d.line([(w - 70, y - 25), (w - 70, 50), (70, 50), (70, y - 25)], fill=color, width=width)
            head(70, y - 25, 0, 1)
            alt = "存在合法的反馈或迭代设计。"
        elif case == "gap":
            alt = "可能有刻意留白、遮挡或人工排版偏差。"
        elif case == "dashed":
            alt = "规则间隔可能是线型约定，不宜判定路径断裂。"
        if case in ("forward", "reverse", "both"):
            tools = ["node", "arrow", "path", "endpoint"]
    p = plan(dict(diagram=kind, roi=[0, 0, 1000, 1000], nodes=boxes, tools=tools))
    item = dict(region="ALL", location=location, finding=finding, direction="neutral", alternative=alt)
    return im, p, dict(checked=finding, observations=[item] if tools else [])


def pairs(index, seed=42):
    im, p, evidence = render(index, seed)
    yield [im], PLANNER, p
    _, task, extra = PAPER_ROLES["connections"]
    tiles = paper_tiles(*im.size)
    names = [f"Z{i + 1}" for i in extra]
    images = [im, contact_sheet([(f"connections {k} 1", im.crop(tiles[k][0])) for k in names], side=448)]
    result = measure(im, p)
    if "detail_xyxy" in result:
        names.append("CONNECT")
        images.append(contact_sheet([("connections CONNECT 1", im.crop(result["detail_xyxy"]))], side=448))
    prompt = expert_prompt("connections", list(REGIONS) + names, task) + evidence_prompt(result)
    prompt += " Z 表示从原图按位置取出的局部，编号只供定位。每条观察应指出能看清的具体对象。"
    yield images, prompt, evidence
