"""Generate paired planning and evidence tasks from known plotting parameters."""
import random

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, ScalarFormatter
from PIL import Image

from . import PLANNER, TOOLS, evidence_prompt, measure, plan
from ..paper import PAPER_ROLES, paper_tiles
from ..prompts import expert_prompt
from ..views import REGIONS, contact_sheet


def render(index, seed=42):
    rng = random.Random(seed + index)
    fig = Figure(figsize=(rng.choice([6, 7, 8]), 4.5), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([rng.uniform(.115, .18), rng.uniform(.12, .18),
                       rng.uniform(.60, .71), rng.uniform(.68, .76)])
    kind = ("bar", "bar", "scatter", "line", "dual", "log", "heatmap", "pie", "other")[index % 9]
    color = rng.choice(["#286eb0", "#b24035", "#237757", "#674597"])
    values = rng.sample(range(20, 86), 5)
    ix = rng.randrange(5)
    x = range(1, 6)
    bar = None
    chart = kind
    sx, sy = "linear", "linear"
    tools = list(TOOLS)
    ax.set(xlim=(.4, 5.6), ylim=(0, 100), xticks=list(x), yticks=list(range(0, 101, 20)))
    ax.tick_params(labelsize=12)
    if kind in ("bar", "scatter"):
        if kind == "bar":
            ax.bar(x, values, color=color, width=rng.uniform(.45, .76))
            sx = "category"
            ax.set_xticks(list(x), list("ABCDE"))
        else:
            ax.scatter(x, values, s=120, color=color)
        printed = values.copy()
        conflict = index % 9 == 1 or (kind == "scatter" and (index//9) % 2)
        if conflict:
            printed[ix] += 12 if values[ix] < 70 else -12
        for a, v, label in zip(x, values, printed):
            ax.text(a, v+3, str(label), ha="center", fontsize=12)
        location = f"从左数第{ix+1}个{'柱顶' if kind == 'bar' else '散点'}"
        finding = f"标注 {printed[ix]}，按纵轴位置约为 {values[ix]}，" + ("有偏差，需复核。" if conflict else "二者相符。")
        alt = "先排除标签归属、OCR 误读和人工标注错误。" if conflict else "舍入和像素误差会影响读数，吻合不说明来源。"
    elif kind in ("dual", "log", "line"):
        chart = "line"
        tools.remove("consistency")
        if kind == "dual":
            sy = "dual"
            right = ax.twinx()
            right.plot(x, list(reversed(values)), color="#f28e2b")
            right.set_ylim(0, 200)
            location, finding = "左右纵轴", "两套刻度范围不同，不能共用换算关系。"
            alt = "不同系列可能使用不同的纵轴或单位。"
        elif kind == "log":
            sy = "log"
            ax.set_yscale("log")
            ax.set_ylim(1, 1000)
            ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
            ax.yaxis.set_major_formatter(ScalarFormatter())
            location, finding = "左侧纵轴", "1、10、100、1000 刻度按相同倍数递增。"
            alt = "这是对数刻度，等距不要求数值等差。"
        else:
            location, finding = "折线的第一个点", f"横轴为 1 时纵轴读数约 {values[0]}。"
            alt = "线宽和标记尺寸可能影响位置。"
        ax.plot(x, values, "o-", color=color, linewidth=2)
    elif kind == "heatmap":
        sx = sy = "category"
        ax.clear()
        data = np.array(rng.sample(range(16), 16)).reshape(4, 4)
        mat = ax.imshow(data, cmap="viridis", interpolation="nearest")
        bar = fig.colorbar(mat, ax=ax).ax
        tools = ["ocr", "geometry", "color", "chart2table"]
        i, j = np.unravel_index(data.argmax(), data.shape)
        location, finding = f"第{i+1}行第{j+1}列", "黄色单元格对应色标高端。"
        alt = "需按当前色标确认方向，不同配色可能颠倒。"
    elif kind == "pie":
        sx = sy = "none"
        ax.clear()
        ax.pie(values, labels=list("ABCDE"), autopct="%1.1f%%")
        tools = ["ocr", "geometry", "color", "chart2table"]
        location, finding = "饼图 A 扇区", f"标注约 {100*values[0]/sum(values):.1f}%。"
        alt = "百分比取整会影响总和。"
    else:
        ax.set_axis_off()
        ax.text(.5, .5, "Input  →  Encoder  →  Output", transform=ax.transAxes, ha="center")
        sx = sy = "none"
        tools = []
        location, finding, alt = "全图", "流程示意图无数值轴。", "无需按数值图表解释。"
    canvas.draw()
    image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")

    def box(obj):
        x0, y0, x1, y1 = obj.get_position().extents
        return [round(1000*v) for v in (x0, 1-y1, x1, 1-y0)]

    p = plan(dict(chart=chart, x_scale=sx, y_scale=sy, tools=tools,
                  plot=box(ax) if tools else [0, 0, 1000, 1000], colorbar=box(bar) if bar else None))
    observation = dict(region="ALL", location=location, finding=finding, direction="neutral", alternative=alt)
    return image, p, dict(checked=location + "已核对。" if tools else finding, observations=[observation] if tools else [])


def pairs(index, seed=42):
    image, p, evidence = render(index, seed)
    yield [image], PLANNER, p
    _, task, extra = PAPER_ROLES["encoding"]
    tiles = paper_tiles(*image.size)
    names = [f"Z{i+1}" for i in extra]
    sheet = contact_sheet([(f"encoding {k} 1", image.crop(tiles[k][0])) for k in names], side=448)
    prompt = expert_prompt("encoding", list(REGIONS)+names, task)
    prompt += evidence_prompt(measure(image, p))
    prompt += " Z 表示从原图按位置取出的局部，编号只供定位。每条观察应指出能看清的具体对象。"
    yield [image, sheet], prompt, evidence
