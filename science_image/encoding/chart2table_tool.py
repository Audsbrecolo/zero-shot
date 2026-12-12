"""Recover a coordinate table offline; allow an additional PP-Chart2Table transcription."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from .axis_tool import value_at


def primary(axes, dimension):
    if not axes or axes["dual_" + dimension]:
        return {}
    sides = ("left", "right") if dimension == "y" else ("bottom", "top")
    valid = [axes["axes"][side] for side in sides if axes["axes"][side]["status"] == "ok"]
    return valid[0] if len(valid) == 1 else {}


def recover(marks, axes):
    x_axis, y_axis = primary(axes, "x"), primary(axes, "y")
    rows = []
    total = sum(m["area_px"] for m in marks if m["kind"] == "sector")
    for m in marks:
        if m["kind"] == "sector" and total:
            rows.append(dict(id=m["id"], kind="sector", rgb=m["rgb"],
                             segmented_pct=100*m["area_px"]/total))
        if m["kind"] == "cell":
            rows.append(dict(id=m["id"], kind="cell", pixel=m["xy"], rgb=m["rgb"]))
        if m["kind"] not in ("bar", "point", "curve"):
            continue
        for x, y in (m["samples"] if "samples" in m else [m["xy"]]):
            rows.append(dict(id=m["id"], kind=m["kind"], pixel=[x, y],
                             x=value_at(x_axis, x), y=value_at(y_axis, y)))
    return rows


@lru_cache(maxsize=1)
def _model():
    from paddleocr import ChartParsing
    return ChartParsing(model_name="PP-Chart2Table", device="cpu")


def transcribe(image):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "chart.png"
        image.save(path)
        item = next(iter(_model().predict(input={"image": str(path)}, batch_size=1)))
        return item["result"].strip()
