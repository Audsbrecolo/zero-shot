"""Check nearby printed values against calibrated positions without assigning provenance."""
import math
import re

from .axis_tool import value_at
from .chart2table_tool import primary


def rounding(text):
    s = re.split(r"[%°μA-DF-Za-df-z/²³]", text)[0].strip()
    m = re.fullmatch(r"[+-]?\d*(?:\.(\d*))?(?:[Ee]([+-]?\d+))?", s)
    if not m:
        return .5
    power = int(m[2] or 0) - len(m[1] or "")
    return .5 * 10.**max(-40, min(40, power))


def check(tokens, marks, axes, chart):
    if not axes:
        return {"status": "no_axes", "checks": []}
    axis = primary(axes, "y")
    if not axis:
        reason = "dual_y" if axes["dual_y"] else "uncalibrated"
        return {"status": reason, "checks": []}
    if chart not in ("bar", "scatter"):
        return {"status": "no_unambiguous_labels", "checks": []}

    left, top, right, bottom = axes["plot"]
    candidates = []
    for m in marks:
        if m["kind"] not in ("bar", "point"):
            continue
        x, y = m["xy"]
        expected = value_at(axis, y)
        if expected is None:
            continue
        # The top of a negative, floating or stacked bar need not encode the printed value.
        if m["kind"] == "bar":
            if axis["slope"] >= 0 or abs(m["box"][3]-bottom) > max(6, .025*(bottom-top)):
                continue
        hits = []
        for t in tokens:
            a, b, c, d = t["box"]
            if ("value" not in t or t["confidence"] < .70 or not left < (a+c)/2 < right
                    or t["unit"] and t["unit"] != axis["unit"]):
                continue
            if abs((a+c)/2-x) <= max(5, .43*(m["box"][2]-m["box"][0])) and -2 <= y-d <= max(12, 2*(d-b)):
                hits.append(t)
        if len(hits) == 1:
            candidates.append((m, hits[0], expected))
    checks = []
    for m, token, expected in candidates:
        if sum(t is token for _, t, _ in candidates) != 1:
            continue
        margin = (axis["error_px"]+3) / abs(axis["slope"])
        if axis["scale"] == "log":
            if margin > 10:
                continue
            margin = expected * (10**margin-1)
        tolerance = rounding(token["text"]) + margin
        delta = abs(expected-token["value"])
        if all(math.isfinite(v) for v in (delta, tolerance)):
            checks.append(dict(id=m["id"], mark_box=m["box"], label_box=token["box"],
                               printed=token["value"], measured=expected, delta=delta, tolerance=tolerance,
                               status="check_again" if delta > tolerance else "consistent",
                               alternative="核对 OCR、小数位、误差线、标签归属、截轴和堆叠方式"))
    return {"status": "ok" if checks else "no_unambiguous_labels", "checks": checks}
