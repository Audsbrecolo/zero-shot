"""Collect review candidates, keeping ordinary diagram conventions as alternatives."""

from itertools import combinations

from ..encoding import color_tool


def review(layout, labels, links, matches, registrations):
    panels = layout["panels"]
    findings = []

    def note(kind, ids, alternative, **measurements):
        findings.append(dict(kind=kind, panels=ids, alternative=alternative, **measurements))

    for index, ids in labels["duplicates"].items():
        note("repeated_index", ids, "嵌套面板可能独立编号，需核对 OCR", index=index)
    if labels["missing_between"]:
        note("index_gap", [], "可能是裁剪、编号跨图延续或漏识别", missing=labels["missing_between"])
    if labels["out_of_order"]:
        note("index_order", [], "可能先按列编号或沿流程阅读", order=labels["order"])
    for overlap in layout["overlaps"]:
        note("overlap", overlap["pair"], "可能是内嵌放大图或定位偏差", iou=overlap["iou"])
    for gap in layout["unoccupied"]:
        note("grid_gap", [], "可能是非规则布局或漏检", box=gap["box"])
    for p in panels:
        if p["near_white_pct"] > 99.5:
            note("near_blank", [p["id"]], "空白掩膜或定位偏差")
        if p.get("title_role", "unknown") not in ("unknown", p["role_hint"]) and p["role_hint"] != "unknown":
            note("role_disagreement", [p["id"]], "标题关联或模型提议可能有误")
    for p, q in combinations(panels, 2):
        if "swatch" in p and "swatch" in q and p["title"]["text"] == q["title"]["text"]:
            delta = color_tool.distance(p["swatch"]["rgb"], q["swatch"]["rgb"])
            if delta > 15:
                note("swatch_change", [p["id"], q["id"]], "面板可独立定义图例，需确认色块归属", delta_e=delta)
    linked = {frozenset(r["pair"]): r["relation"] for r in links}
    by_id = {p["id"]: p for p in panels}
    scores = {frozenset(m["pair"]): m["whole"]["ssim"] for m in matches if "whole" in m}
    for link in links:
        if link["relation"] != "input_to_result" or link["axis"] != "row":
            continue
        source, target = (by_id[k] for k in link["pair"])
        # Check the proposed row against competing rows in the same output column.
        expected = scores.get(frozenset(link["pair"]))
        for q in panels:
            if q["col"] != target["col"] or q["row"] == target["row"] or q["role"] != target["role"]:
                continue
            other = scores.get(frozenset((source["id"], q["id"])))
            if expected is not None and other is not None and other >= 0.93 and other > expected + 0.25:
                note(
                    "cross_row_match",
                    [source["id"], q["id"]],
                    "先核实样本顺序及方法是否改变了图像",
                    expected=target["id"],
                    same_row_ssim=expected,
                    other_row_ssim=other,
                )
    for m in matches:
        if m["status"] != "measured":
            continue
        relation = linked.get(frozenset(m["pair"]))
        if m["whole"]["ssim"] >= 0.93 and m["whole"]["phash_distance"] <= 7:
            note("similar_panels", m["pair"], "共享输入、对照组或变化细微的结果均可相似", relation=relation)
        elif m["local"]:
            note(
                "shared_region",
                m["pair"],
                "可能是同一对象的放大图、共享背景或重复纹理",
                matched_xyxy=m["local"]["matched_xyxy"],
            )
    for r in registrations:
        if r.get("focus_iou", 1) < 0.4 and r["overlap_fraction"] > 0.7:
            note("zoom_location", r["pair"], "先排除模型选框偏移、边框及配准误差", iou=r["focus_iou"])
    return findings
