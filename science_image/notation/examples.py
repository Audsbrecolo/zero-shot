"""Generate two supervised tasks per figure, with no source or benchmark labels."""

import io
import random

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from ..paper import PAPER_ROLES, paper_tiles
from ..prompts import expert_prompt
from ..views import REGIONS, contact_sheet
from . import PLANNER, evidence_prompt, measure, plan

CASES = (
    "same",
    "spelling",
    "lookalike",
    "font",
    "gap",
    "broken",
    "joined",
    "jpeg",
    "subscript",
    "superscript",
    "formula",
    "bracket",
    "operator",
    "equivalent",
    "prefix",
    "dimension",
    "density",
    "axes",
    "other",
)


def render(index, seed=42):
    rng = random.Random(index + seed)
    case = CASES[index % len(CASES)]
    w, h = rng.randrange(650, 790), rng.randrange(320, 460)
    im = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(im)
    color = rng.choice(("#132654", "#195948", "#222222", "#522045"))
    word, typo = rng.choice(
        [
            ("Encoder", "Encodcr"),
            ("Decoder", "Decodcr"),
            ("Pooling", "PooIing"),
            ("Attention", "Attentlon"),
            ("Feature", "Featurc"),
        ]
    )
    labels = [word, word]
    kind = "term"
    tools = ["glyph", "consistency"]
    finding = f"两框均标注 {word}。"
    alternative = "同名模块可重复使用。"
    if case == "spelling":
        labels[1] = typo
        finding = f"两个框分别写作 {word} 和 {typo}，拼写有差异。"
        alternative = "需排除不同模块名、人工笔误及 OCR 混淆。"
    elif case == "lookalike":
        kind, labels = "symbol", ["O1", "01"]
        finding = "首字符外形相近，需复核字母 O 与数字 0。"
        alternative = "字形相近，可能使用不同编号规则。"
    elif case in ("gap", "broken", "joined", "font", "jpeg"):
        tools.append("typography")
        if case == "gap":
            labels[1] = word[:2] + "  " + word[2:]
            finding = "第二处开头两个字母后的间隔较大。"
            alternative = "可能有意分词或字距设置不同。"
        if case == "broken":
            finding = "第二处首字符中部可见横向空隙。"
            alternative = "遮挡、局部擦除或栅格化均可导致缺笔。"
        if case == "joined":
            finding = "第二处相邻字符间有横向连接。"
            alternative = "可能是连字或图线穿过文字。"
        if case == "font":
            finding = f"两处均为 {word}，笔画末端的形状不同。"
            alternative = "不同字体也会造成轮廓差异。"
        if case == "jpeg":
            alternative = "压缩和缩放可能影响边缘清晰度。"
    elif case in ("subscript", "superscript"):
        kind, tools = "symbol", ["typography", "consistency"]
        if case == "subscript":
            labels = ["H₂SO₄", "H2SO4"]
            finding = "第一处数字下标，第二处为普通数字，两处表示可兼容。"
        else:
            labels = ["10⁻³", "10³"]
            finding = "两处指数的负号不同。"
        alternative = "纯文本标注和不同数值均可能合理，先确认符号用途。"
    elif case in ("formula", "bracket", "operator"):
        kind, tools = "formula", ["formula", "typography"]
        labels = [{"formula": "E = mc²", "bracket": "f(x = y", "operator": "α + β ="}[case]]
        finding = {
            "formula": "c 右上方有指数 2。",
            "bracket": "左括号没有可见的配对右括号。",
            "operator": "等号后未见完整表达式。",
        }[case]
        alternative = "需核对公式排版、换行或裁剪边界。"
    elif case in ("equivalent", "prefix", "dimension", "density"):
        kind, tools = "unit", ["unit", "consistency", "typography"]
        n = rng.randint(1, 8)
        labels, finding = {
            "equivalent": ([f"{n} mA", f"{1000 * n} μA"], "两处电流经单位换算后相同。"),
            "prefix": ([f"{n} mA", f"{n} MA"], "单位前缀大小写不同，对应量级不同。"),
            "dimension": (["Temperature (mA)"], "温度标签搭配了电流单位。"),
            "density": (["mF cm⁻²", "mF/cm²"], "面积分母的两种单位写法等价。"),
        }[case]
        alternative = "需排除前缀误读、不同物理量或人工标注错误。"
    elif case == "axes":
        kind, tools = "unit", ["unit", "typography"]
        labels = ["Temperature (K)", "Current (V)"]
        finding = "第二处电流标注使用电压单位 V。"
        alternative = "可能是人工笔误或坐标标题放错位置。"
    elif case == "other":
        draw.line([(35, h - 40), (w // 2, 55), (w - 35, h - 95)], fill=color, width=3)
        return (
            im,
            plan(dict(kind="other", boxes=[], tools=[])),
            dict(checked="图中没有可读标注。", observations=[]),
        )

    vertical = rng.choice([True, False])
    centers = (
        [(w // 2, h // 2)]
        if len(labels) == 1
        else (
            [(w // 2, h // 4), (w // 2, 3 * h // 4)] if vertical else [(w // 4, h // 2), (3 * w // 4, h // 2)]
        )
    )
    font_name = rng.choice(["DejaVu Sans", "DejaVu Serif"])
    size = rng.randint(24, 34)
    boxes = []
    for i, (text, (x, y)) in enumerate(zip(labels, centers, strict=True)):
        x, y = x + rng.randrange(-24, 25), y + rng.randrange(-25, 26)
        if case == "font" and i:
            font_name = "DejaVu Serif" if font_name == "DejaVu Sans" else "DejaVu Sans"
        font = ImageFont.truetype(font_manager.findfont(font_name), size)
        while font.getlength(text) > w * 0.38 and len(labels) > 1:
            size -= 1
            font = font.font_variant(size=size)
        box = draw.textbbox((x, y), text, font=font, anchor="mm")
        a, b, c, d = box
        if kind == "term":
            draw.rounded_rectangle((a - 18, b - 18, c + 18, d + 18), radius=8, outline=color, width=2)
        elif kind == "unit":
            draw.line((a - 9, b - 42, a - 9, b - 16, c + 9, b - 16), fill=color, width=2)
        draw.text((x, y), text, font=font, anchor="mm", fill=color)
        if i and case in ("broken", "joined"):
            mid = (b + d) // 2
            width = round(font.getlength(text[0]))
            if case == "broken":
                draw.rectangle((a, mid - 1, a + width - 1, mid + 1), fill="white")
            else:
                draw.line(
                    (a + width // 2, mid, a + width + round(font.getlength(text[1]) * 0.6), mid),
                    fill=color,
                    width=2,
                )
        boxes.append(
            [round(1000 * z / s) for z, s in zip((a - 7, b - 7, c + 7, d + 7), (w, h, w, h), strict=True)]
        )
    if case == "jpeg":
        buf = io.BytesIO()
        im.resize((w // 2, h // 2)).save(buf, format="JPEG", quality=38)
        im = Image.open(buf).convert("RGB").resize((w, h))
    if len(boxes) == 1 and "consistency" in tools:
        tools.remove("consistency")
    p = plan(dict(kind=kind, boxes=boxes, tools=tools))
    location = "TEXT1 与 TEXT2" if len(labels) > 1 else "TEXT1"
    item = dict(
        region="TEXT2" if len(labels) > 1 else "TEXT1",
        location=location,
        finding=finding,
        direction="neutral",
        alternative=alternative,
    )
    observations = [item]
    if case == "axes":
        item["location"] = "TEXT2"
        observations.insert(
            0,
            dict(
                region="TEXT1",
                location="TEXT1",
                finding="温度标注与单位 K 相符。",
                direction="neutral",
                alternative="常规单位不能确定图像来源。",
            ),
        )
    return im, p, dict(checked=f"已检查 {location} 的文字与符号。", observations=observations)


def pairs(index, seed=42):
    image, p, evidence = render(index, seed)
    yield [image], PLANNER, p
    _, task, extra = PAPER_ROLES["notation"]
    tiles = paper_tiles(*image.size)
    names = [f"Z{i + 1}" for i in extra]
    images = [image, contact_sheet([(f"notation {k} 1", image.crop(tiles[k][0])) for k in names], side=448)]
    result = measure(image, p)
    if result["regions"]:
        names.extend(r["id"] for r in result["regions"])
        images.append(
            contact_sheet(
                [(f"notation {r['id']} 1", image.crop(r["box"])) for r in result["regions"]], side=448
            )
        )
    prompt = expert_prompt("notation", list(REGIONS) + names, task) + evidence_prompt(result)
    prompt += " Z 表示从原图按位置取出的局部，编号只供定位。每条观察应指出能看清的具体对象。"
    yield images, prompt, evidence
